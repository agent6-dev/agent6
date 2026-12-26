// SPDX-License-Identifier: Apache-2.0
//! The syscall filter for both confined levels.

use std::collections::BTreeMap;
use std::io;

use seccompiler::{
    BpfProgram, BpfProgramRef, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition,
    SeccompFilter, SeccompRule, TargetArch,
};

use super::plan;

type Rules = BTreeMap<i64, Vec<SeccompRule>>;

/// Install the filters for good. Where several apply to a call, the kernel takes the refusal.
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
    // One filter has one answer.
    refuse(denied()?, libc::EPERM, arch)?;
    let missing = BTreeMap::from([(plan::MISSING_SYSCALL, vec![])]);
    refuse(missing, libc::ENOSYS, arch)?;
    #[cfg(target_arch = "x86_64")]
    refuse_x32()?;
    Ok(())
}

/// The calls that answer `EPERM`. One without rules is refused whole, else where a rule matches.
fn denied() -> io::Result<Rules> {
    let mut rules: Rules = plan::DENIED_SYSCALLS.iter().map(|s| (*s, vec![])).collect();
    let mut refuse_where = |syscall, conditions| {
        let rule = SeccompRule::new(conditions)
            .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?;
        rules.entry(syscall).or_default().push(rule);
        io::Result::Ok(())
    };

    // One rule per bit: rules for a syscall are OR-ed, conditions within a rule
    // are AND-ed, so a single MaskedEq(0o6000) would only catch a mode that set
    // BOTH -- `chmod 4755` sets just S_ISUID.
    for (syscall, mode_arg, flags) in plan::setid_writes() {
        for bit in plan::SETID_BITS {
            let mut conditions = vec![masked(mode_arg, bit, bit)?];
            if let Some((flags_arg, wanted)) = flags {
                conditions.push(masked(flags_arg, wanted as u64, wanted as u64)?);
            }
            refuse_where(syscall, conditions)?;
        }
    }

    // One rule per type: rules are OR-ed, conditions
    // AND-ed, so testing both types in one rule would match neither.
    for (syscall, mode_arg) in plan::MKNOD_SYSCALLS {
        for kind in plan::DEVICE_TYPES {
            refuse_where(syscall, vec![masked(mode_arg, plan::FILE_TYPE_MASK, kind)?])?;
        }
    }

    let (syscall, flags_arg, flag) = plan::NEW_USER_NAMESPACE;
    refuse_where(syscall, vec![masked(flags_arg, flag, flag)?])?;
    Ok(rules)
}

/// Match a call whose argument has `value` in the bits of `mask`.
fn masked(argument: u8, mask: u64, value: u64) -> io::Result<SeccompCondition> {
    let test = SeccompCmpOp::MaskedEq(mask);
    SeccompCondition::new(argument, SeccompCmpArgLen::Dword, test, value)
        .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))
}

/// Install a filter that answers `errno` to the calls of `rules` and allows all others.
fn refuse(rules: Rules, errno: i32, arch: TargetArch) -> io::Result<()> {
    let refusal = SeccompAction::Errno(errno as u32);
    let filter = SeccompFilter::new(rules, SeccompAction::Allow, refusal, arch)
        .map_err(|e| io::Error::other(format!("seccomp build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| io::Error::other(format!("seccomp compile: {e}")))?;
    install(&program)
}

/// Refuse each call under its second number, the one with bit 30 set. A kernel built with x32
/// runs the call and reports the same architecture, and the other filters match exact numbers.
#[cfg(target_arch = "x86_64")]
fn refuse_x32() -> io::Result<()> {
    let step = |code, jt, jf, k| seccompiler::sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    };
    let refusal = libc::SECCOMP_RET_ERRNO | libc::EPERM as u32;
    install(&[
        // The number of the call, at offset 0 of what a filter reads.
        step(libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, 0, 0, 0),
        step(libc::BPF_JMP | libc::BPF_JSET | libc::BPF_K, 0, 1, 1 << 30),
        step(libc::BPF_RET | libc::BPF_K, 0, 0, refusal),
        step(libc::BPF_RET | libc::BPF_K, 0, 0, libc::SECCOMP_RET_ALLOW),
    ])
}

fn install(program: BpfProgramRef) -> io::Result<()> {
    seccompiler::apply_filter(program).map_err(|e| io::Error::other(format!("seccomp apply: {e}")))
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
    /// The mount family and the calls that enter or leave a namespace, named here too.
    const MOUNTS_AND_NAMESPACES: [i64; 13] = [
        libc::SYS_fsconfig,
        libc::SYS_fsmount,
        libc::SYS_fsopen,
        libc::SYS_fspick,
        libc::SYS_mount,
        libc::SYS_mount_setattr,
        libc::SYS_move_mount,
        libc::SYS_open_tree,
        467, // open_tree_attr on both supported architectures
        libc::SYS_pivot_root,
        libc::SYS_setns,
        libc::SYS_umount2,
        libc::SYS_unshare,
    ];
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

    /// The error of a call; an argument that is not given is 0.
    fn errno<const N: usize>(nr: i64, args: [i64; N]) -> i32 {
        let arg = |i: usize| args.get(i).copied().unwrap_or(0);
        let rc = unsafe { libc::syscall(nr, arg(0), arg(1), arg(2), arg(3), arg(4)) };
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
    /// except for three argument checks that also return `EPERM`".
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

    /// An ordinary user has EPERM from the kernel for some of them too, so this test alone does
    /// not prove those: `the_unconditional_denials_include_pidfd_getfd_but_not_pidfd_open` does.
    #[test]
    fn every_mount_call_and_every_move_between_namespaces_answers_eperm() {
        // A descriptor of -1, a null path and an unknown flag: the kernel refuses each call to all.
        const UNKNOWN: i64 = 1 << 31;
        let answers = under_filter(|| {
            MOUNTS_AND_NAMESPACES.map(|nr| (nr, errno(nr, [-1, 0, UNKNOWN, 0, UNKNOWN])))
        });
        assert_eq!(answers, MOUNTS_AND_NAMESPACES.map(|nr| (nr, libc::EPERM)));
    }

    /// docs/security.md, Devices and processes, Seccomp: "A command cannot make a user
    /// namespace".
    #[test]
    fn a_new_user_namespace_is_refused_and_every_other_clone_reaches_the_kernel() {
        let answers = under_filter(|| {
            // The kernel answers EINVAL to CLONE_FS beside either, so no namespace is made here.
            let [user, mounts] = [libc::CLONE_NEWUSER, libc::CLONE_NEWNS];
            let clone = |new| errno(libc::SYS_clone, [i64::from(new | libc::CLONE_FS)]);
            [clone(user), clone(mounts), errno(libc::SYS_clone3, [0, 0])]
        });
        assert_eq!(answers, [libc::EPERM, libc::EINVAL, libc::ENOSYS]);
    }

    /// docs/security.md, Devices and processes, Seccomp: "On `x86_64` a call under its x32
    /// number returns `EPERM`."
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_call_under_its_x32_number_answers_eperm() {
        // Without the filter a kernel without x32 answers ENOSYS, and one with it the pid.
        let answer = under_filter(|| errno(libc::SYS_getpid | 0x4000_0000, []));
        assert_eq!(answer, libc::EPERM);
    }

    #[test]
    fn a_thread_and_a_command_start_and_end() {
        let ended = under_filter(|| {
            let thread = std::thread::spawn(|| 7).join().unwrap();
            let command = std::process::Command::new("true").status().unwrap();
            (thread, command.code())
        });
        assert_eq!(ended, (7, Some(0)));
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
