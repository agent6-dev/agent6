// SPDX-License-Identifier: Apache-2.0
//! The syscall filter for both confined levels.

use std::io;

use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};

use super::plan;

pub fn apply_seccomp() -> io::Result<()> {
    // PR_SET_NO_NEW_PRIVS
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let arch = if cfg!(target_arch = "x86_64") {
        TargetArch::x86_64
    } else if cfg!(target_arch = "aarch64") {
        TargetArch::aarch64
    } else {
        // Fail closed: `full` and `partial` promise a seccomp filter, and a
        // silent no-op would report isolation that was never installed. The
        // supported set is mirrored by sandbox/detect.py (auto degrades,
        // explicit refuses, both before this point on agent6's own path).
        return Err(io::Error::other(
            "no seccomp filter for this architecture (filters exist for \
             x86_64 and aarch64); set isolation = \"none\" to run without one",
        ));
    };

    let mut rules: std::collections::BTreeMap<i64, Vec<seccompiler::SeccompRule>> =
        plan::DENIED_SYSCALLS.iter().map(|s| (*s, vec![])).collect();

    // One rule per bit: rules for a syscall are OR-ed, conditions within a rule
    // are AND-ed, so a single MaskedEq(0o6000) would only catch a mode that set
    // BOTH -- `chmod 4755` sets just S_ISUID.
    for (syscall, mode_arg, flags) in plan::setid_writes() {
        for bit in plan::SETID_BITS {
            let mut conds = vec![seccompiler::SeccompCondition::new(
                mode_arg,
                seccompiler::SeccompCmpArgLen::Dword,
                seccompiler::SeccompCmpOp::MaskedEq(bit),
                bit,
            )
            .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?];
            if let Some((flags_arg, wanted)) = flags {
                conds.push(
                    seccompiler::SeccompCondition::new(
                        flags_arg,
                        seccompiler::SeccompCmpArgLen::Dword,
                        seccompiler::SeccompCmpOp::MaskedEq(wanted as u64),
                        wanted as u64,
                    )
                    .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?,
                );
            }
            rules.entry(syscall).or_default().push(
                seccompiler::SeccompRule::new(conds)
                    .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
    }

    // One rule per type: rules are OR-ed, conditions
    // AND-ed, so testing both types in one rule would match neither.
    for (syscall, mode_arg) in plan::MKNOD_SYSCALLS {
        let mut per_type = Vec::new();
        for kind in plan::DEVICE_TYPES {
            per_type.push(
                seccompiler::SeccompRule::new(vec![seccompiler::SeccompCondition::new(
                    mode_arg,
                    seccompiler::SeccompCmpArgLen::Dword,
                    seccompiler::SeccompCmpOp::MaskedEq(plan::FILE_TYPE_MASK),
                    kind,
                )
                .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?])
                .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
        rules.entry(syscall).or_default().append(&mut per_type);
    }

    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,                     // default
        SeccompAction::Errno(libc::EPERM as u32), // matched (denied)
        arch,
    )
    .map_err(|e| io::Error::other(format!("seccomp build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| io::Error::other(format!("seccomp compile: {e}")))?;
    seccompiler::apply_filter(&program)
        .map_err(|e| io::Error::other(format!("seccomp apply: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    #[cfg(not(target_arch = "aarch64"))]
    const MISSING: &CStr = c"/proc/self/agent6-missing/x";
    const NAME: &CStr = c"x";
    /// Every call that takes a mode, named here rather than read from the filter's tables.
    const CALLS: &[i64] = &[
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_chmod,
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_creat,
        libc::SYS_fchmod,
        libc::SYS_fchmodat,
        FCHMODAT2,
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_mknod,
        libc::SYS_mknodat,
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_open,
        libc::SYS_openat,
    ];
    /// fchmodat2 on both supported architectures.
    const FCHMODAT2: i64 = 452;
    const OPEN_FLAGS: [i32; 7] = [
        libc::O_RDONLY,
        libc::O_WRONLY | libc::O_TRUNC,
        libc::O_DIRECTORY,
        libc::O_TMPFILE & !libc::O_DIRECTORY,
        libc::O_CREAT | libc::O_WRONLY,
        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
        libc::O_TMPFILE | libc::O_RDWR,
    ];

    fn opens(nr: i64) -> bool {
        #[cfg(not(target_arch = "aarch64"))]
        if nr == libc::SYS_open {
            return true;
        }
        nr == libc::SYS_openat
    }

    fn makes_nodes(nr: i64) -> bool {
        #[cfg(not(target_arch = "aarch64"))]
        if nr == libc::SYS_mknod {
            return true;
        }
        nr == libc::SYS_mknodat
    }

    /// Arguments the kernel refuses whatever the mode: a missing path, or descriptor -1.
    fn args(nr: i64, mode: u64, flags: i32) -> [i64; 4] {
        #[cfg(not(target_arch = "aarch64"))]
        let missing = MISSING.as_ptr() as i64;
        let (name, mode, flags) = (NAME.as_ptr() as i64, mode as i64, i64::from(flags));
        match nr {
            libc::SYS_fchmod => [-1, mode, 0, 0],
            libc::SYS_openat => [-1, name, flags, mode],
            libc::SYS_fchmodat | FCHMODAT2 | libc::SYS_mknodat => [-1, name, mode, 0],
            #[cfg(not(target_arch = "aarch64"))]
            libc::SYS_open => [missing, flags, mode, 0],
            #[cfg(not(target_arch = "aarch64"))]
            libc::SYS_chmod | libc::SYS_creat | libc::SYS_mknod => [missing, mode, 0, 0],
            _ => panic!("no probe for syscall {nr}"),
        }
    }

    /// What docs/security.md promises, independent of how the filter spells it.
    fn denied(nr: i64, mode: u64, flags: i32) -> bool {
        let setid = mode & 0o6000 != 0;
        let creates = flags & libc::O_CREAT != 0 || flags & libc::O_TMPFILE == libc::O_TMPFILE;
        let device = [libc::S_IFBLK, libc::S_IFCHR]
            .iter()
            .any(|kind| mode & u64::from(libc::S_IFMT) == u64::from(*kind));
        (setid && (creates || !opens(nr))) || (device && makes_nodes(nr))
    }

    /// The kernel itself answers EPERM for a directory node, with or without the filter.
    fn eperm(nr: i64, mode: u64, flags: i32) -> bool {
        let directory = mode & u64::from(libc::S_IFMT) == u64::from(libc::S_IFDIR);
        denied(nr, mode, flags) || (directory && makes_nodes(nr))
    }

    fn errno(nr: i64, args: [i64; 4]) -> i32 {
        let rc = unsafe { libc::syscall(nr, args[0], args[1], args[2], args[3]) };
        assert!(rc < 0, "syscall {nr} {args:?} succeeded");
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    /// Run `probe` on a thread of its own under the real filter, which ends with the thread.
    fn under_filter<T: Send + 'static>(probe: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::spawn(move || {
            apply_seccomp().unwrap();
            probe()
        })
        .join()
        .unwrap()
    }

    /// docs/security.md, Devices and processes, Seccomp: "Other calls pass the filter
    /// except for two argument checks that also return `EPERM`".
    #[test]
    fn a_denied_call_answers_eperm_and_other_calls_reach_the_kernel() {
        let answers = under_filter(|| {
            [
                errno(libc::SYS_pidfd_getfd, [-1, 0, 0, 0]),
                errno(libc::SYS_close, [-1, 0, 0, 0]),
            ]
        });
        assert_eq!(answers, [libc::EPERM, libc::EBADF]);
    }

    /// docs/security.md, Devices and processes, Seccomp: "Modes with `S_ISUID` or `S_ISGID`
    /// fail", "Ordinary chmod passes.", "`open` or `openat` with `O_CREAT` or `O_TMPFILE`" and
    /// "`mknod` and `mknodat` cannot create character or block devices."
    #[test]
    fn the_filter_denies_setid_modes_creating_opens_and_device_nodes_and_nothing_else() {
        // Every 16-bit mode for each call, under each open flag set for open and openat:
        // 1,376,256 calls on x86_64.
        let wrong = under_filter(|| {
            let mut wrong = Vec::new();
            for &nr in CALLS {
                let flag_sets: &[i32] = if opens(nr) { &OPEN_FLAGS } else { &[0] };
                for &flags in flag_sets {
                    for mode in 0..=0o177_777_u64 {
                        let answer = errno(nr, args(nr, mode, flags));
                        if (answer == libc::EPERM) != eperm(nr, mode, flags) {
                            wrong.push((nr, format!("{mode:#o}"), format!("{flags:#o}"), answer));
                        }
                    }
                }
            }
            wrong
        });
        assert!(
            wrong.is_empty(),
            "{} wrong answers: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(8)]
        );
    }

    /// Every flag bit and pair of bits reaches the mode check exactly when it asks for a new file.
    #[test]
    fn open_reaches_the_mode_check_for_every_creating_flag_combination() {
        // Every one or two of the low 23 flag bits, with a setid and an ordinary mode.
        let bits: Vec<i32> = (0..23).map(|bit| 1 << bit).collect();
        let mut flag_sets: Vec<i32> = bits.clone();
        for (i, a) in bits.iter().enumerate() {
            flag_sets.extend(bits[i + 1..].iter().map(|b| a | b));
        }
        let wrong = under_filter(move || {
            let mut wrong = Vec::new();
            for &nr in CALLS.iter().filter(|nr| opens(**nr)) {
                for &flags in &flag_sets {
                    for mode in [0o4755, 0o2755, 0o755] {
                        let answer = errno(nr, args(nr, mode, flags));
                        if (answer == libc::EPERM) != denied(nr, mode, flags) {
                            wrong.push((nr, format!("{mode:#o}"), format!("{flags:#o}"), answer));
                        }
                    }
                }
            }
            wrong
        });
        assert!(
            wrong.is_empty(),
            "{} wrong answers: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(8)]
        );
    }
}
