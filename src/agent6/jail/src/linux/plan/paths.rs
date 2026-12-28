// SPDX-License-Identifier: Apache-2.0
//! Path decisions for the Linux root plan, given the launcher's observations.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use nix::errno::Errno;
use nix::mount::MsFlags;

use super::{system_binds, MountSpec, Plan, RO_FLOOR, RW_FLOOR};
use crate::Policy;

impl Plan {
    /// Check the workspace and each confined write source, then put the real path that each hidden
    /// name leads to in its place. A name that leads to nothing goes.
    pub fn prepare_paths(
        &mut self,
        cwd: PathBuf,
        resolve: impl FnMut(&Path) -> Option<PathBuf>,
    ) -> Result<(), String> {
        let confined = self.confined();
        let policy = &mut self.policy;
        policy.cwd = cwd;
        if confined {
            // A recursive write grant on / under partial would cover the host.
            let root = Path::new("/");
            if policy.cwd == root {
                return Err(
                    "workspace / is the whole filesystem; a jail needs a folder below it".into(),
                );
            }
            refuse_root_grant(policy, root)?;
        }
        policy.hide_paths = real_paths(&policy.hide_paths, resolve);
        Ok(())
    }
}

// A function of its own for the proof in docs/sandbox/Launcher/Root.lean.
fn refuse_root_grant(policy: &Policy, root: &Path) -> Result<(), String> {
    for grant in &policy.extra_rw_paths {
        if grant_source(policy, grant) == root {
            return Err(format!(
                "write grant {} is the whole filesystem; grant the folders a command writes",
                grant.display()
            ));
        }
    }
    Ok(())
}

// A function of its own for the proof in docs/sandbox/Launcher/Root.lean.
fn real_paths(
    names: &[PathBuf],
    mut resolve: impl FnMut(&Path) -> Option<PathBuf>,
) -> Vec<PathBuf> {
    let mut real = Vec::new();
    for name in names {
        if let Some(path) = resolve(name) {
            real.push(path);
        }
    }
    real
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum SourceKind {
    Workspace,
    ReadGrant,
    WriteGrant,
    ToolFolder,
    Device,
    ProtectedPath,
}

/// A configured path and the path the launcher opens for it, once and following no link.
#[derive(Debug, PartialEq)]
pub struct Source<'a> {
    pub kind: SourceKind,
    name: &'a Path,
    pub path: &'a Path,
}

pub fn sources(policy: &Policy) -> impl Iterator<Item = Source<'_>> {
    use SourceKind::*;
    let workspace = std::iter::once((Workspace, policy.cwd.as_path()));
    let listed = [
        (ReadGrant, &policy.extra_ro_paths),
        (WriteGrant, &policy.extra_rw_paths),
        (ToolFolder, &policy.tool_paths),
        (Device, &policy.extra_device_paths),
        (ProtectedPath, &policy.extra_protect_paths),
    ]
    .into_iter()
    .flat_map(|(kind, names)| names.iter().map(move |name| (kind, name.as_path())));
    workspace.chain(listed).map(|(kind, name)| Source {
        kind,
        name,
        path: match kind {
            ReadGrant | WriteGrant | ToolFolder => grant_source(policy, name),
            Workspace | Device | ProtectedPath => name,
        },
    })
}

impl Source<'_> {
    /// Say why the start fails on an open error; None leaves the path out as absent.
    pub fn refusal(&self, error: Errno) -> Option<String> {
        use SourceKind::*;
        let system = io::Error::from(error);
        match (error, self.kind) {
            (Errno::ENOSYS | Errno::EPERM, _) => Some(format!(
                "the launcher cannot open paths without following links (openat2: {}): this needs \
                 Linux 5.6 and a seccomp profile that allows the call.",
                error.desc()
            )),
            (Errno::ELOOP, kind) => Some(format!(
                "{self}: a symbolic link is on this path, and a jail follows none. {}",
                if kind == Device {
                    "Name the device the link leads to."
                } else {
                    "The path became a link after agent6 resolved it. Start again to have it \
                     checked again."
                }
            )),
            // The launcher's own shortage says nothing about the path.
            (Errno::EMFILE | Errno::ENFILE | Errno::ENOMEM, _) => {
                Some(format!("{self} cannot be opened: {system}"))
            }
            (_, Workspace) => Some(format!("{self} cannot be resolved: {system}")),
            (_, Device) => Some(format!("{self} is not present on the host: {system}")),
            _ => None,
        }
    }
}

impl fmt::Display for Source<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            SourceKind::Workspace => "workspace",
            SourceKind::ReadGrant => "read grant",
            SourceKind::WriteGrant => "write grant",
            SourceKind::ToolFolder => "tool folder",
            SourceKind::Device => "extra_device path",
            SourceKind::ProtectedPath => "protected path",
        };
        write_name(f, kind, self.name, self.path)
    }
}

fn write_name(f: &mut fmt::Formatter<'_>, kind: &str, name: &Path, source: &Path) -> fmt::Result {
    write!(f, "{kind} {}", name.display())?;
    if source != name {
        write!(f, " (bound from {})", source.display())?;
    }
    Ok(())
}

pub fn grant_source<'a>(policy: &'a Policy, grant: &'a Path) -> &'a Path {
    let sources = &policy.grant_sources;
    match sources.iter().position(|(name, _)| name == grant) {
        Some(at) => &sources[at].1,
        None => grant,
    }
}

/// What a bind that the jail holds shows.
#[derive(Debug, PartialEq)]
pub struct Shown {
    /// The real path on the host.
    pub source: PathBuf,
    /// Its name in the jail.
    pub name: PathBuf,
}

/// Name each place where a bind shows a hidden path, once: a mask goes there.
///
/// Every path of `hidden` is a real one. One that no bind shows has no place in the jail.
pub fn mask_places(hidden: &[PathBuf], binds: &[Shown]) -> Vec<PathBuf> {
    let mut places = Vec::new();
    for bind in binds {
        for path in hidden {
            let Some(place) = place_under(bind, path) else {
                continue;
            };
            if !places.contains(&place) {
                places.push(place);
            }
        }
    }
    places
}

// A function of its own for the proof in docs/sandbox/Launcher/Masks.lean.
fn place_under(bind: &Shown, path: &Path) -> Option<PathBuf> {
    let Ok(rest) = path.strip_prefix(&bind.source) else {
        return None;
    };
    // Joining an empty rest would append a slash to the name of a file.
    Some(bind.name.iter().chain(rest).collect())
}

pub fn under_root(root: &Path, path: &Path) -> PathBuf {
    root.join(path.strip_prefix("/").unwrap_or(path))
}

pub fn recursive_bind(source: &Path, target: PathBuf) -> MountSpec<'_> {
    MountSpec {
        source,
        target,
        fs_type: "",
        flags: MsFlags::MS_BIND | MsFlags::MS_REC,
        options: "",
    }
}

/// What the launcher finds at a mount point, opened below the new root with no link followed.
#[derive(Debug, PartialEq)]
pub enum Found<H> {
    /// The handle of what is there.
    Opened(H),
    Absent,
    LinkAtEnd,
    LinkOnTheWay,
}

impl<H> Found<H> {
    /// The handle, or the system's error, for a mount point of the jail's own.
    pub fn handle(self) -> Result<H, Errno> {
        match self {
            Self::Opened(handle) => Ok(handle),
            Self::Absent => Err(Errno::ENOENT),
            Self::LinkAtEnd | Self::LinkOnTheWay => Err(Errno::ELOOP),
        }
    }
}

/// The mounts that fail the start at a link, beside a write grant.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Needed {
    Workspace,
    Device,
    ProtectedPath,
    HiddenPath,
}

/// Say why the start fails where a link is at a mount point or on the way to it.
pub fn link_refusal(mount: Needed, name: &Path) -> String {
    const REMOVE: &str = "Remove the link, or the grant that shows it.";
    let (kind, place, remedy) = match mount {
        Needed::Workspace => ("workspace", ", inside an earlier grant", GRANT_TARGET),
        Needed::Device => (
            "extra_device path",
            "",
            "Name the device the link leads to.",
        ),
        Needed::ProtectedPath => ("protected path", "", REMOVE),
        Needed::HiddenPath => ("hidden path", "", REMOVE),
    };
    format!(
        "{kind} {}: a symbolic link is on the way to its mount point{place}, and no mount goes \
         through a link. {remedy}",
        name.display()
    )
}

const GRANT_TARGET: &str = "Grant the link's target.";

#[derive(Debug, PartialEq, Clone, Copy)]
enum GrantAccess {
    Read,
    Write,
}

#[derive(Debug, PartialEq)]
pub struct Grant<'a> {
    name: &'a Path,
    pub source: &'a Path,
    access: GrantAccess,
}

#[derive(Debug, PartialEq)]
pub enum GrantPass {
    Outside,
    Inside,
    ThroughMasks,
}

impl GrantPass {
    fn includes(&self, policy: &Policy, masks: &[PathBuf], name: &Path) -> bool {
        match self {
            Self::Outside => !name.starts_with(&policy.cwd),
            Self::Inside => name.starts_with(&policy.cwd),
            Self::ThroughMasks => masks
                .iter()
                .any(|mask| name.starts_with(mask) && name != mask),
        }
    }

    /// Only `ThroughMasks` reads `masks`, the places of the masks.
    pub fn grants<'a>(
        self,
        policy: &'a Policy,
        masks: &'a [PathBuf],
        mut exists: impl FnMut(&Path) -> bool,
    ) -> impl Iterator<Item = Result<Grant<'a>, String>> {
        use GrantAccess::*;
        let reads = (&policy.extra_ro_paths, Read);
        let writes = (&policy.extra_rw_paths, Write);
        let order = match self {
            Self::Outside | Self::Inside => [reads, writes],
            Self::ThroughMasks => [writes, reads],
        };
        order
            .into_iter()
            .flat_map(|(names, access)| names.iter().map(move |name| (name, access)))
            .filter_map(move |(name, access)| self.grant(policy, masks, &mut exists, name, access))
    }

    // A function of its own for the proof in docs/sandbox/Launcher/Grant.lean.
    fn grant<'a>(
        &self,
        policy: &'a Policy,
        masks: &[PathBuf],
        exists: &mut impl FnMut(&Path) -> bool,
        name: &'a Path,
        access: GrantAccess,
    ) -> Option<Result<Grant<'a>, String>> {
        if !self.includes(policy, masks, name) {
            return None;
        }
        let source = grant_source(policy, name);
        if !exists(source) {
            return None;
        }
        // A mask can cover a read that a system bind normally supplies.
        if *self != Self::ThroughMasks && under_system_bind(name) {
            return match access {
                GrantAccess::Read => None,
                GrantAccess::Write => Some(Err(format!(
                    "write grant {} sits under a read-only system mount",
                    name.display()
                ))),
            };
        }
        Some(Ok(Grant {
            name,
            source,
            access,
        }))
    }
}

// A function of its own for the proof in docs/sandbox/Launcher/Grant.lean.
fn under_system_bind(name: &Path) -> bool {
    for dir in system_binds() {
        if name.starts_with(dir) {
            return true;
        }
    }
    false
}

impl fmt::Display for Grant<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.access {
            GrantAccess::Read => "read grant",
            GrantAccess::Write => "write grant",
        };
        write_name(f, kind, self.name, self.source)
    }
}

#[derive(Debug, PartialEq)]
pub enum MountPoint<H> {
    Create,
    Reuse(H),
    Skip,
}

impl Grant<'_> {
    pub fn target(&self, root: &Path) -> Result<PathBuf, String> {
        if self.name == Path::new("/") {
            return Err(format!(
                "{self}: the root directory cannot be granted: bound over the jail's own root it would \
                 replace every mount the sandbox is made of. Grant the directories a command needs."
            ));
        }
        if self.name == Path::new("/dev") {
            return Err(format!(
                "{self}: /dev cannot be granted: bound over the jail's device nodes it opens none of them, \
                 and no command could start. Name a device in sandbox.extra_device_paths."
            ));
        }
        Ok(under_root(root, self.name))
    }

    /// Recreating an existing name would write through the earlier bind.
    pub fn mount_point<H>(&self, found: Found<H>) -> Result<MountPoint<H>, String> {
        let place = match found {
            Found::Absent => return Ok(MountPoint::Create),
            Found::Opened(handle) => return Ok(MountPoint::Reuse(handle)),
            // The earlier bind already shows the link. Mounting through it
            // would let that bind choose the target of a write grant.
            _ if self.access == GrantAccess::Read => return Ok(MountPoint::Skip),
            Found::LinkAtEnd => "already at",
            Found::LinkOnTheWay => "on the way to",
        };
        Err(format!(
            "{self}: a symbolic link is {place} its mount point, inside an earlier grant, and no \
             mount goes through a link. {GRANT_TARGET}"
        ))
    }

    pub fn floor(&self) -> MsFlags {
        match self.access {
            GrantAccess::Read => RO_FLOOR,
            GrantAccess::Write => RW_FLOOR,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Protection<'a> {
    Skip,
    Escape(&'a Path),
    Bind {
        mount: MountSpec<'a>,
        directory: bool,
        floor: MsFlags,
    },
}

/// Bind from the host, not through a recursive parent bind. A user namespace
/// can reject the latter or a plain bind over a locked child mount.
pub fn protect<'a>(
    cwd: &Path,
    workspace: &Path,
    resolved: Option<&'a Path>,
    is_dir: impl FnOnce(&Path) -> bool,
) -> Protection<'a> {
    let Some(source) = resolved else {
        return Protection::Skip;
    };
    // A link at the protected name must not bring an outside tree into the jail.
    let Ok(rel) = source.strip_prefix(cwd) else {
        return Protection::Escape(source);
    };
    Protection::Bind {
        mount: recursive_bind(source, workspace.join(rel)),
        directory: is_dir(source),
        floor: RO_FLOOR,
    }
}

/// The flags of a mask. A folder's is writable until each grant inside it is back.
pub const MASK_FLOOR: MsFlags = RO_FLOOR.union(MsFlags::MS_NOEXEC);

/// A mask goes onto `point`, the handle of its target.
#[derive(Debug, PartialEq)]
pub enum MaskStep<'a, H> {
    Directory {
        mount: MountSpec<'a>,
        point: H,
    },
    File {
        bind: MountSpec<'a>,
        point: H,
        create: bool,
        floor: MsFlags,
    },
    Unlink(&'a Path),
}

/// Open each target in turn: an earlier mask can hide a later one or change its kind.
///
/// A link ends the start. Skipped, it would leave the path readable where only a grant shows it.
pub fn mask_steps<'a, H: 'a>(
    root: &'a Path,
    names: &'a [PathBuf],
    empty: &'a Path,
    mut open: impl FnMut(&Path) -> Result<Found<H>, String> + 'a,
    is_dir: impl Fn(&H) -> bool + 'a,
) -> impl Iterator<Item = Result<MaskStep<'a, H>, String>> {
    let mut targets = names.iter().filter_map(move |name| {
        let target = under_root(root, name);
        match open(&target) {
            Ok(Found::Opened(point)) => Some(Ok((target, point))),
            Ok(Found::Absent) => None,
            Ok(Found::LinkAtEnd | Found::LinkOnTheWay) => {
                Some(Err(link_refusal(Needed::HiddenPath, name)))
            }
            Err(error) => Some(Err(error)),
        }
    });
    // The file binds keep the inode alive without a writable name.
    let mut unlink = None;
    std::iter::from_fn(move || {
        let (target, point) = match targets.next() {
            Some(Ok(target)) => target,
            Some(Err(error)) => return Some(Err(error)),
            None => return unlink.take().map(|empty| Ok(MaskStep::Unlink(empty))),
        };
        Some(Ok(if is_dir(&point) {
            MaskStep::Directory {
                mount: MountSpec {
                    source: Path::new("tmpfs"),
                    target,
                    fs_type: "tmpfs",
                    flags: RW_FLOOR | MsFlags::MS_NOEXEC,
                    options: "mode=0755",
                },
                point,
            }
        } else {
            MaskStep::File {
                bind: MountSpec {
                    source: empty,
                    target,
                    fs_type: "",
                    flags: MsFlags::MS_BIND,
                    options: "",
                },
                point,
                create: unlink.replace(empty).is_none(),
                floor: MASK_FLOOR,
            }
        }))
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod exhaustive_tests;
