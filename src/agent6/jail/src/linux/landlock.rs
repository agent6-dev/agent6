// SPDX-License-Identifier: Apache-2.0
//! Filesystem rules and the scopes inherited by every job in the jail.

use std::fs;
use std::io;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

use landlock::{
    Access, AccessFs, BitFlags, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreated,
    RulesetCreatedAttr, Scope, ABI,
};

use crate::{io_err, Policy};

/// The Landlock access sets both isolation levels build their rules from.
struct LandlockSets {
    /// Every right the ruleset restricts: the full ABI::V3 set. A right left
    /// out here is not restricted at all, so it is never narrower than `all`.
    handled: BitFlags<AccessFs>,
    /// The writable grant (cwd, /tmp, extra_rw_paths): everything but the
    /// creation of device nodes, which no rule grants.
    all: BitFlags<AccessFs>,
    /// Read plus execute (`from_read` carries Execute): the system paths and
    /// operator tool dirs a spawned binary runs from, and the read half of
    /// the device and protected-path grants.
    read: BitFlags<AccessFs>,
    /// Read without execute, for /proc.
    read_noexec: BitFlags<AccessFs>,
}

fn landlock_sets() -> LandlockSets {
    let handled = AccessFs::from_all(ABI::V3);
    let read = AccessFs::from_read(ABI::V3);
    LandlockSets {
        handled,
        all: handled & !AccessFs::MakeChar & !AccessFs::MakeBlock,
        read,
        read_noexec: read & !AccessFs::Execute,
    }
}

pub fn landlock_full(policy: &Policy) -> io::Result<RulesetCreated> {
    // `full` runs in the pivoted rootfs, where the workspace and the private /tmp
    // are writable and the system dirs are read-only binds.
    // ABI::V3 (not V1/V2): V2 added LANDLOCK_ACCESS_FS_REFER, without which
    // every cross-directory rename/hardlink fails EXDEV -- that breaks `cargo`
    // (hardlinks build artifacts between target/ subdirs), `mv` across dirs, and
    // similar tools even inside fully-writable paths. V3 added
    // LANDLOCK_ACCESS_FS_TRUNCATE, which MUST be handled: Landlock leaves any
    // right the ruleset does not handle unrestricted, so a V2 handled set never
    // checks truncate(2)/ftruncate(2) and a jailed child could zero any file it
    // can name outside its write grants (the run state dir, ~/.ssh) with no
    // write access at all. Granting these on rw paths only lets the child act
    // within hierarchies it can already write; the crate's best-effort mode
    // drops TRUNCATE (and REFER) on kernels too old to know them, matching
    // sandbox/landlock.py, which masks the same bit below its ABI.
    // MakeChar/MakeBlock are HANDLED and granted by no rule: a right the ruleset
    // handles and never grants is denied, while an unhandled one is left
    // unrestricted by the kernel. Device-node creation is denied here by
    // Landlock, by the user namespace (the child holds no CAP_MKNOD in the
    // initial one) and by the mode rule in seccomp.rs.
    let sets = landlock_sets();
    let ruleset = Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?;
    let ruleset = ruleset
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))?;
    let mut ruleset = ruleset;
    // Only mounted paths and their synthetic parents exist in the pivoted root.
    // ReadDir lists those names without granting file reads, execution or writes.
    let root = PathFd::new("/").map_err(io_err)?;
    ruleset = ruleset
        .add_rule(PathBeneath::new(root, AccessFs::ReadDir))
        .map_err(|e| io::Error::other(format!("rule root listing: {e}")))?;
    if let Ok(fd) = PathFd::new(policy.cwd.as_path()) {
        ruleset = ruleset
            .add_rule(PathBeneath::new(fd, sets.all))
            .map_err(|e| io::Error::other(format!("rule cwd: {e}")))?;
    }
    // /tmp is a fresh private tmpfs in this jail's own mount namespace (mounted
    // in setup_rootfs), discarded when the jail exits. Grant it RW so toolchain
    // caches that key off $HOME or TMPDIR work (go-build, cargo, pip/uv); the
    // tmpfs is isolated, so RW here cannot reach the host. Mirrors the partial
    // isolation level, which already grants /tmp RW.
    // /dev/shm is the same deal: this jail's own tmpfs, and POSIX shared memory
    // is ordinary for real toolchains (a headless chromium aborts without it).
    // Mounting it without granting it would have been a mount that does nothing.
    for writable in ["/tmp", "/dev/shm"] {
        if let Ok(fd) = PathFd::new(writable) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule {writable}: {e}")))?;
        }
    }
    // /proc is the jail's OWN freshly-mounted procfs (private PID namespace,
    // see setup_rootfs), so reading it reveals only jail-local processes and
    // read-only kernel views -- the same exposure every container runtime
    // grants. Read WITHOUT execute. Without this rule every /proc read dies
    // EACCES and toolchains fail in confusing ways: go resolves GOROOT via
    // /proc/self/exe (observed: go 1.26 "cannot find GOROOT", the model then
    // rewrites verify.sh to fight the sandbox), python reads /proc/cpuinfo,
    // ps needs the listing.
    if let Ok(fd) = PathFd::new("/proc") {
        ruleset = ruleset
            .add_rule(PathBeneath::new(fd, sets.read_noexec))
            .map_err(|e| io::Error::other(format!("rule /proc: {e}")))?;
    }
    for ro in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev"] {
        if let Ok(fd) = PathFd::new(ro) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule {ro}: {e}")))?;
        }
    }
    // The jail's own devpts (setup_rootfs): the pty master opens through /dev/ptmx, a
    // symlink into it, and the slaves beneath it open read-write. Only this instance
    // is reachable: the host's /dev/pts is not mounted in the jail.
    if let Ok(fd) = PathFd::new("/dev/pts") {
        ruleset = ruleset
            .add_rule(PathBeneath::new(
                fd,
                AccessFs::ReadFile | AccessFs::WriteFile,
            ))
            .map_err(|e| io::Error::other(format!("rule /dev/pts: {e}")))?;
    }
    // Operator tool dirs (mounted at real locations in setup_rootfs): read+exec.
    for tp in &policy.tool_paths {
        if let Ok(fd) = PathFd::new(tp) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule tool: {e}")))?;
        }
    }
    // Grant WriteFile on the harmless sink devices. /dev/null and /dev/full
    // are bind-mounted from the host (see setup_rootfs) and pytest's logging
    // plugin opens /dev/null O_WRONLY|O_APPEND when log_file is configured,
    // which would otherwise EACCES under the /dev read-only rule above and
    // surface as INTERNALERROR. WriteFile on these specific inodes does not
    // grant create/symlink/unlink and cannot be used to escape the jail.
    for dev in ["null", "zero", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }
    // Operator-granted device nodes: read+write on the node itself, so an
    // open(O_RDWR) succeeds; WriteFile on a device inode grants no
    // create/unlink and ioctl is outside Landlock's file scope.
    for dev in &policy.extra_device_paths {
        if let Ok(fd) = PathFd::new(dev) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read | AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule dev {}: {e}", dev.display())))?;
        }
    }
    // Extra paths are bind-mounted by setup_rootfs at their REAL locations.
    // Without a matching Landlock rule the child would get EACCES on them
    // despite the mount, so grant the access here too. Paths that didn't
    // exist on the host were skipped at mount time, so PathFd::new simply
    // fails and is ignored; a ro grant under a system bind got no mount of
    // its own, but the rule on the real path applies to the covering bind's
    // content just the same.
    for ro in &policy.extra_ro_paths {
        if let Ok(fd) = PathFd::new(ro) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule ro {}: {e}", ro.display())))?;
        }
    }
    for rw in &policy.extra_rw_paths {
        if let Ok(fd) = PathFd::new(rw) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", rw.display())))?;
        }
    }
    Ok(ruleset)
}

/// Grant recursive RW under `dir` on everything EXCEPT the protect paths,
/// descending only into the directories that actually contain one.
///
/// Comparing each entry to the protect set by equality let a protect path
/// NESTED below an entry (a machine bundle at `ops/deploy.asm.toml`, whose
/// top-level entry is `ops/`) be covered by that ancestor's recursive grant, so
/// the jailed child could rewrite the machine's own spec and scripts. Landlock
/// rules combine permissively, so an ancestor grant always wins -- the sibling
/// `rw_paths` loop refuses such an ancestor outright for this reason. Here the
/// carve-out is kept precise instead: descending grants the siblings normally
/// and leaves only the protected leaf ungranted, which matches `full`, where
/// each protect path is re-bound read-only at its real nested location.
fn grant_rw_carved(
    mut ruleset: RulesetCreated,
    dir: &Path,
    protect_set: &std::collections::HashSet<PathBuf>,
    canon_cwd: &Path,
    access_all: BitFlags<AccessFs>,
) -> io::Result<RulesetCreated> {
    let entries = match fs::read_dir(dir) {
        Ok(it) => it,
        Err(e) => {
            // Fail CLOSED, don't fail the launch: a directory we cannot
            // enumerate simply gets no RW grants for its children (they stay
            // read-only), matching the skip-and-warn of the outside-cwd path
            // below. Propagating the error made one unreadable directory
            // anywhere below cwd abort every jailed command.
            eprintln!(
                "agent6-jail: partial: no rw grants under {} (read_dir: {e})",
                dir.display()
            );
            return Ok(ruleset);
        }
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
        // Skip an entry that IS a protect path, or (via a symlink) resolves AT
        // OR BELOW one. `PathFd::new` follows symlinks and Landlock attaches to
        // the resolved inode, so granting RW on such an entry would make the
        // protected file writable by its own direct path -- the exact bypass a
        // `ops/link -> scripts/step.py` symlink gave. `starts_with` covers the
        // protect path itself (equality) and the descendant case; the ANCESTOR
        // direction -- this entry CONTAINS a protect path -- is the descent
        // below. `contains(&p)` keeps the pre-canonicalize form for an entry
        // that could not be canonicalized.
        if protect_set.contains(&p) || protect_set.iter().any(|prot| canon.starts_with(prot)) {
            continue;
        }
        // A top-level symlink whose real target escapes cwd would otherwise
        // get a recursive RW rule on that outside inode (PathFd::new follows
        // symlinks; Landlock attaches to the resolved inode), letting the
        // child write outside the workspace and defeating cwd confinement
        // under partial. Skip any entry that does not resolve
        // inside cwd. Mirrors the strip_prefix(cwd) check in setup_rootfs.
        if !canon.starts_with(canon_cwd) {
            eprintln!(
                "agent6-jail: partial: skipping rw grant on {} (resolves outside cwd to {})",
                p.display(),
                canon.display()
            );
            continue;
        }
        // The skip above dropped every entry at or below a protect path, so a
        // hit here means this directory CONTAINS a protect path (is an ancestor
        // of one) -- descend and grant its non-protected children.
        if canon.is_dir() && protect_set.iter().any(|prot| prot.starts_with(&canon)) {
            ruleset = grant_rw_carved(ruleset, &p, protect_set, canon_cwd, access_all)?;
            continue;
        }
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, access_all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", p.display())))?;
        }
    }
    Ok(ruleset)
}

pub fn landlock_partial(policy: &Policy) -> io::Result<RulesetCreated> {
    // `partial` runs in the real filesystem. We protect the host by
    // listing exactly the paths the child may read or write: its own cwd
    // (read+write), the extra_rw_paths, /tmp (write), and the system dirs
    // (read+execute only).
    // V3 handled set (TRUNCATE included): see landlock_full for why
    // handling truncate matters. It matters more here -- `partial` has no
    // mount-namespace RO binds to fall back on, so Landlock is the only thing
    // standing between a jailed child and truncating files outside its grants.
    // Device nodes: MakeChar/MakeBlock handled and granted nowhere, so Landlock
    // denies their creation (see landlock_full). It matters most HERE:
    // `partial` has no user namespace, so under sudo the child is real root
    // with no MS_NODEV bind, and this, the mode rule in seccomp.rs and
    // drop_capabilities are the locks left.
    let sets = landlock_sets();
    // `partial` shares the host's network namespace, so the Landlock scope (ABI 6)
    // is all that keeps a jailed command off a host daemon's abstract unix socket;
    // best-effort, so an older kernel enforces no scope and the Python side warns.
    let ruleset = Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))?;
    let mut ruleset = ruleset;

    // protect_paths: in `partial` we cannot do a bind-remount-RO (no mount
    // namespace). Instead, we DON'T grant RW on cwd as a whole. We grant R
    // on cwd recursively (so .git etc. stay readable), then enumerate
    // cwd's top-level entries and grant RW only to the ones that are not
    // in the protect set. Landlock rules are purely additive within a
    // single ruleset, so if no rule grants W on a path, writes to it are
    // denied.
    //
    // Limitation (deliberate, secure side of the tradeoff): a directory the
    // walk had to DESCEND into because it CONTAINS a protect path gets RW rules
    // on its non-protected children but NOT on the directory itself, so
    // creating/unlinking a NEW entry directly in it is denied (overwriting an
    // existing child still works). Granting the dir its own create/remove
    // rights would, under Landlock's recursive rules, also grant them over the
    // protected subtree -- reopening a delete-then-recreate bypass of the
    // protected file -- so we keep it denied. A machine writing an output
    // beside its bundle therefore fails on `partial` but works on `full` (which
    // re-binds each protect path RO instead of carving). Same for new
    // top-level entries at the root of cwd.
    let has_protect = !policy.extra_protect_paths.is_empty();
    let protect_set: std::collections::HashSet<PathBuf> = policy
        .extra_protect_paths
        .iter()
        .filter_map(|p| p.canonicalize().ok().or_else(|| Some(p.clone())))
        .collect();

    if has_protect {
        // R on cwd recursively, so protected paths remain readable.
        if let Ok(fd) = PathFd::new(&policy.cwd) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| {
                    io::Error::other(format!("rule r cwd {}: {e}", policy.cwd.display()))
                })?;
        }
        // RW only on non-protected top-level entries.
        ruleset = grant_rw_carved(ruleset, &policy.cwd, &protect_set, &policy.cwd, sets.all)?;
    } else {
        // No protect set: original behavior, RW on cwd as a whole.
        if let Ok(fd) = PathFd::new(&policy.cwd) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| {
                    io::Error::other(format!("rule rw cwd {}: {e}", policy.cwd.display()))
                })?;
        }
    }

    // Read+write: /tmp and any explicitly granted rw paths. NOT /dev/shm, which
    // `full` grants: there it is the jail's own tmpfs, here it would be the
    // HOST's, shared with every other process of this user. A `partial` jail
    // cannot run a browser regardless (no /proc grant, and granting that would
    // hand a command the agent's own environ), so the compatibility it would
    // buy is not there to buy.
    let mut rw_paths: Vec<PathBuf> = vec![PathBuf::from("/tmp")];
    for p in &policy.extra_rw_paths {
        rw_paths.push(policy.grant_source(p).to_path_buf());
    }
    // Operator-granted device nodes: `partial` has no mount namespace, so the
    // grant IS this Landlock rule -- read+write on the host node (open O_RDWR;
    // ioctl on the opened fd is outside Landlock's file scope). The same
    // char/block check `full`'s rootfs applies: anything else refuses loudly.
    for dev in &policy.extra_device_paths {
        let meta = fs::symlink_metadata(dev).map_err(|e| {
            io::Error::other(format!(
                "extra_device path {} is not present on the host: {e}",
                dev.display()
            ))
        })?;
        let ft = meta.file_type();
        if !(ft.is_char_device() || ft.is_block_device()) {
            return Err(io::Error::other(format!(
                "extra_device path {} is not a character or block device",
                dev.display()
            )));
        }
        if let Ok(fd) = PathFd::new(dev) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read | AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule dev {}: {e}", dev.display())))?;
        }
    }
    for p in &rw_paths {
        // Skip any rw_path that would shadow a protect_path: Landlock combines
        // permissively, so a blanket RW grant on an ancestor of a protected path
        // defeats the carve-out. Compare the CANONICAL rw_path (protect_set is
        // canonical too) so a symlinked rw_path resolving to a protect ancestor
        // can't slip past -- PathFd::new below follows the symlink.
        let canon_p = p.canonicalize().unwrap_or_else(|_| p.clone());
        if has_protect && protect_set.iter().any(|prot| prot.starts_with(&canon_p)) {
            eprintln!(
                "agent6-jail: partial: skipping rw grant on {} (would shadow a protect_path)",
                p.display()
            );
            continue;
        }
        if let Ok(fd) = PathFd::new(p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", p.display())))?;
        }
    }

    // Read+execute: system dirs the child needs to load libraries / spawn binaries. Not
    // /dev: a rule on the directory would cover the host's /dev/shm (every process of this
    // user's shared memory), so the device nodes get rules of their own below.
    let mut ro_paths: Vec<PathBuf> = vec![
        PathBuf::from("/usr"),
        PathBuf::from("/bin"),
        PathBuf::from("/sbin"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/etc"),
    ];
    for p in &policy.extra_ro_paths {
        ro_paths.push(policy.grant_source(p).to_path_buf());
    }
    // Operator tool dirs (uv etc.): read+exec at their real host paths (`partial`
    // runs in the real filesystem, so no bind mount is needed, only the grant).
    for p in &policy.tool_paths {
        ro_paths.push(p.clone());
    }
    for p in &ro_paths {
        if let Ok(fd) = PathFd::new(p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule ro {}: {e}", p.display())))?;
        }
    }
    // The device nodes a command reads: the set setup_rootfs binds, one rule each.
    for dev in ["null", "zero", "urandom", "random", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::ReadFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }
    // Same sink-device carve-out as landlock_full; see comment there.
    for dev in ["null", "zero", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }

    Ok(ruleset)
}

/// Scope `scopes` (abstract sockets, signals) to this launcher's Landlock domain and its jobs.
/// A kernel below Landlock ABI 6 enforces none.
pub fn scope_to_jail(scopes: BitFlags<Scope>) -> io::Result<()> {
    Ruleset::default()
        .scope(scopes)
        .map_err(io_err)?
        .create()
        .map_err(io_err)?
        .restrict_self()
        .map_err(io_err)?;
    Ok(())
}

pub fn restrict(ruleset: &RulesetCreated, required: bool) -> io::Result<()> {
    let status = ruleset.try_clone()?.restrict_self().map_err(io_err)?;
    if required && status.ruleset == landlock::RulesetStatus::NotEnforced {
        return Err(io::Error::other(
            "partial isolation requires Landlock; refusing to run unconfined",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landlock_sets_handle_everything_and_the_writable_set_cannot_make_devices() {
        let sets = landlock_sets();
        assert_eq!(sets.handled, AccessFs::from_all(ABI::V3));
        assert!(sets
            .handled
            .contains(AccessFs::MakeChar | AccessFs::MakeBlock));
        assert!(!sets.all.contains(AccessFs::MakeChar));
        assert!(!sets.all.contains(AccessFs::MakeBlock));
        assert_eq!(
            sets.all | AccessFs::MakeChar | AccessFs::MakeBlock,
            sets.handled
        );
    }

    #[test]
    fn landlock_read_carries_execute_and_read_noexec_does_not() {
        let sets = landlock_sets();
        assert!(sets.read.contains(AccessFs::Execute));
        assert!(!sets.read_noexec.contains(AccessFs::Execute));
        assert_eq!(sets.read_noexec | AccessFs::Execute, sets.read);
    }
}
