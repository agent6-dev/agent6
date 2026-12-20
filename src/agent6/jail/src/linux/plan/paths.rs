// SPDX-License-Identifier: Apache-2.0
//! Path decisions for the Linux root plan, given the launcher's observations.

use std::fmt;
use std::path::{Path, PathBuf};

use nix::mount::MsFlags;

use super::{Isolation, MountSpec, Plan, RO_FLOOR, RW_FLOOR, SYSTEM_BINDS};
use crate::Policy;

impl Plan {
    /// Check each confined write source before looking up any hidden name.
    pub fn prepare_paths(
        &mut self,
        cwd: PathBuf,
        mut resolve: impl FnMut(&Path) -> Option<PathBuf>,
    ) -> Result<(), String> {
        let policy = &mut self.policy;
        policy.cwd = cwd;
        if matches!(self.isolation, Isolation::Full | Isolation::Partial) {
            // A recursive write grant on / under partial would cover the host.
            let root = Path::new("/");
            if policy.cwd == root {
                return Err(
                    "workspace / is the whole filesystem; a jail needs a folder below it".into(),
                );
            }
            for grant in &policy.extra_rw_paths {
                if resolve(grant_source(policy, grant)).as_deref() == Some(root) {
                    return Err(format!(
                        "write grant {} is the whole filesystem; grant the folders a command writes",
                        grant.display()
                    ));
                }
            }
        }
        // Mounts use real paths. Mask those as well as the given names.
        let real_hidden = policy
            .hide_paths
            .iter()
            .filter_map(|path| resolve(path))
            .collect();
        extend_hidden(policy, real_hidden);
        Ok(())
    }
}

pub fn grant_source<'a>(policy: &'a Policy, grant: &'a Path) -> &'a Path {
    policy
        .grant_sources
        .iter()
        .find(|(name, _)| name == grant)
        .map_or(grant, |(_, real)| real)
}

/// Each batch excludes names in earlier batches, not duplicates within it.
fn extend_hidden(policy: &mut Policy, mut resolved: Vec<PathBuf>) {
    resolved.retain(|real| !policy.hide_paths.contains(real));
    policy.hide_paths.extend(resolved);

    // A grant exposes its source tree under the grant's name too.
    let mut aliases = Vec::new();
    for path in &policy.hide_paths {
        for (name, source) in &policy.grant_sources {
            let Ok(rel) = path.strip_prefix(source) else {
                continue;
            };
            let alias = if rel.as_os_str().is_empty() {
                name.clone()
            } else {
                name.join(rel)
            };
            if !policy.hide_paths.contains(&alias) {
                aliases.push(alias);
            }
        }
    }
    policy.hide_paths.extend(aliases);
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
    fn includes(&self, policy: &Policy, name: &Path) -> bool {
        match self {
            Self::Outside => !name.starts_with(&policy.cwd),
            Self::Inside => name.starts_with(&policy.cwd),
            Self::ThroughMasks => policy
                .hide_paths
                .iter()
                .any(|hidden| name.starts_with(hidden) && name != hidden),
        }
    }

    /// Check each source only when the preceding grant has finished.
    pub fn grants(
        self,
        policy: &Policy,
        mut exists: impl FnMut(&Path) -> bool,
    ) -> impl Iterator<Item = Result<Grant<'_>, String>> {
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
            .filter_map(move |(name, access)| {
                if !self.includes(policy, name) {
                    return None;
                }
                let source = grant_source(policy, name);
                if !exists(source) {
                    return None;
                }
                // A mask can cover a read that a system bind normally supplies.
                if self != Self::ThroughMasks
                    && SYSTEM_BINDS.iter().any(|dir| name.starts_with(dir))
                {
                    return match access {
                        Read => None,
                        Write => Some(Err(format!(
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
            })
    }
}

impl fmt::Display for Grant<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.access {
            GrantAccess::Read => "read",
            GrantAccess::Write => "write",
        };
        write!(f, "{kind} grant {}", self.name.display())?;
        if self.source != self.name {
            write!(f, " (bound from {})", self.source.display())?;
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
pub enum MountPoint {
    Create,
    Reuse,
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
    pub fn mount_point(&self, is_link: Option<bool>) -> Result<MountPoint, String> {
        match is_link {
            None => Ok(MountPoint::Create),
            Some(false) => Ok(MountPoint::Reuse),
            // The earlier bind already shows the link. Mounting through it
            // would let that bind choose the target of a write grant.
            Some(true) if self.access == GrantAccess::Read => Ok(MountPoint::Skip),
            Some(true) => Err(format!(
                "{self}: a symbolic link is already at its mount point, inside an earlier grant, \
                 and no mount goes through a link. Grant the link's target."
            )),
        }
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

#[derive(Debug, PartialEq)]
pub enum MaskStep<'a> {
    Directory(MountSpec<'a>),
    File {
        bind: MountSpec<'a>,
        create: bool,
        floor: MsFlags,
    },
    Unlink(&'a Path),
}

/// An earlier mask can hide a later target or change its kind.
pub fn mask_steps<'a>(
    root: &'a Path,
    names: &'a [PathBuf],
    empty: &'a Path,
    mut is_dir: impl FnMut(&Path) -> Option<bool> + 'a,
) -> impl Iterator<Item = MaskStep<'a>> {
    let mut targets = names.iter().filter_map(move |name| {
        let target = under_root(root, name);
        is_dir(&target).map(|dir| (target, dir))
    });
    // The file binds keep the inode alive without a writable name.
    let mut unlink = None;
    std::iter::from_fn(move || match targets.next() {
        Some((target, true)) => Some(MaskStep::Directory(MountSpec {
            source: Path::new("tmpfs"),
            target,
            fs_type: "tmpfs",
            flags: RW_FLOOR | MsFlags::MS_NOEXEC,
            options: "mode=0755",
        })),
        Some((target, false)) => Some(MaskStep::File {
            bind: MountSpec {
                source: empty,
                target,
                fs_type: "",
                flags: MsFlags::MS_BIND,
                options: "",
            },
            create: unlink.replace(empty).is_none(),
            floor: RO_FLOOR | MsFlags::MS_NOEXEC,
        }),
        None => unlink.take().map(MaskStep::Unlink),
    })
}

/// A plain remount leaves each grant inside the tmpfs with its own flags.
pub fn seal_mask(target: PathBuf) -> MountSpec<'static> {
    MountSpec {
        source: Path::new(""),
        target,
        fs_type: "",
        flags: MsFlags::MS_REMOUNT | RO_FLOOR | MsFlags::MS_NOEXEC,
        options: "",
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod exhaustive_tests;
