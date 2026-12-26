// SPDX-License-Identifier: Apache-2.0
//! Launcher and child protections that also apply to unconfined commands.

use std::io;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

use nix::sys::signal::{killpg, Signal};
use nix::sys::wait::WaitStatus;
use nix::unistd::Pid;
use serde_json::{json, Value};

use super::{wait, Owner};
use crate::owner::{CommandOwner, Completion};

fn tie_to_parent(cmd: &mut Command) {
    // Between our fork and the prctl the parent can die, leaving the child
    // re-parented and the signal never delivered: re-check the parent and
    // refuse to exec a command nobody owns. getppid/prctl are async-signal
    // -safe (pre_exec contract), and prctl is not in the seccomp denylist
    // (PR_SET_DUMPABLE already runs behind the same filter).
    let parent = std::process::id() as libc::pid_t;
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(io::Error::other(
                    "parent died before the death-signal tie landed",
                ));
            }
            Ok(())
        });
    }
}

/// Version 3 of the capset ABI: two 32-bit words per set.
const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

/// Make this process's /proc entry unreadable to the commands it runs without CAP_SYS_PTRACE.
///
/// The launcher answers every request on its stdout and, under `full`, is PID 1
/// of the jail's own PID namespace. A command that opens `/proc/1/fd/1` writes
/// the line the agent reads as a command result: it can hand itself an exit
/// code, and the real answer then serves the NEXT request, so a verify gate
/// reads the result of a command the model chose. Landlock does not cover it
/// (a pipe reopened through /proc/<pid>/fd is exempt) and neither does the
/// seccomp ptrace deny (reaching another /proc entry is a permission check,
/// not that syscall). With dumpable 0 the check is ptrace_may_access, which
/// demands CAP_SYS_PTRACE in this user namespace -- which every child under
/// `full` and `partial` gives up in `drop_capabilities`. Both halves are needed:
/// the command runs as the launcher's own uid, which passes the same-uid check on
/// its own.
pub fn hide_from_children() -> io::Result<()> {
    if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Drop every capability in the child between fork and exec, under `full` and `partial`.
///
/// The launcher created the jail's user namespace, so it holds a full
/// capability set over everything that namespace owns -- CAP_SYS_PTRACE over
/// itself included -- and a forked child inherits it. A confined command needs
/// no capability: the files it touches are owned by the command's own
/// uid. With uid 0 inside (`--allow-root`) exec would keep the bounding set as
/// the new permitted set, so the child drops everything itself.
/// Async-signal-safe: raw syscalls only.
///
/// # Safety
/// Called inside `pre_exec`, so it must not allocate or take locks.
unsafe fn drop_capabilities() -> io::Result<()> {
    // The bounding set first: what leaves it cannot be regained, file
    // capabilities included. EINVAL means we walked past this kernel's last.
    // EPERM means no CAP_SETPCAP; the bounding set stays, but the capset
    // below still clears effective/permitted/inheritable -- dropping one's
    // own sets needs no capability, so a profile that RETAINS caps without
    // CAP_SETPCAP (an elevated uid, a caps-granting container) still hands
    // the command an empty set rather than keeping CAP_SYS_PTRACE live.
    for cap in 0..=63 {
        if unsafe { libc::prctl(libc::PR_CAPBSET_DROP, cap as libc::c_ulong, 0, 0, 0) } != 0 {
            match io::Error::last_os_error().raw_os_error() {
                Some(libc::EINVAL) | Some(libc::EPERM) => break,
                _ => return Err(io::Error::last_os_error()),
            }
        }
    }
    let header = CapHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let empty = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    let rc = unsafe {
        libc::syscall(
            libc::SYS_capset,
            &header as *const CapHeader,
            empty.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

impl CommandOwner for Owner<'_> {
    type Watch = wait::Watch;

    fn prepare_child(&self, cmd: &mut Command, memory_limit_mib: u64) {
        // One-shot teardown and interactive terminal control use the child's process group.
        cmd.process_group(0);
        tie_to_parent(cmd);
        let mem_bytes: libc::rlim_t = if memory_limit_mib > 0 {
            (memory_limit_mib as libc::rlim_t).saturating_mul(1024 * 1024)
        } else {
            0
        };
        let clear_capabilities = self.clear_capabilities;
        unsafe {
            cmd.pre_exec(move || {
                if clear_capabilities {
                    drop_capabilities()?;
                }
                if mem_bytes == 0 {
                    return Ok(());
                }
                // Clamp to the inherited hard limit: lowering is always
                // permitted, and if the operator's shell already set a
                // stricter hard cap the stricter value wins (never EPERM).
                let mut cur = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::getrlimit(libc::RLIMIT_DATA, &mut cur) != 0 {
                    return Err(io::Error::last_os_error());
                }
                let cap = mem_bytes.min(cur.rlim_max);
                let lim = libc::rlimit {
                    rlim_cur: cap,
                    rlim_max: cap,
                };
                if libc::setrlimit(libc::RLIMIT_DATA, &lim) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    fn running(&mut self, pid: i32) -> bool {
        matches!(wait::observe(pid), Ok(WaitStatus::StillAlive))
    }

    /// Reap the command before sweeping its descendants so its status remains available.
    fn finish(&mut self, mut child: Child) -> io::Result<Completion> {
        let pid = child.id() as i32;
        let signal = if self.children.is_some() {
            // A sibling job can join the group, so target only the held child.
            wait::kill(pid)
        } else {
            killpg(Pid::from_raw(pid), Signal::SIGKILL)
        };
        // A command that changed its uid can refuse the signal and never exit.
        let status = reap_within(&mut child, Instant::now() + crate::STOP_TIMEOUT)?;
        Ok(Completion {
            status,
            survivors: self.cleanup()?,
            error: status.is_none().then(|| unconfirmed(pid, signal)),
        })
    }

    fn background_status(&mut self, pid: i32, stop: bool) -> Value {
        if stop {
            stop_result(pid)
        } else {
            status_result(pid)
        }
    }

    fn cleanup(&mut self) -> io::Result<Vec<i32>> {
        match &mut self.children {
            Some(children) => children.stop(),
            None => Ok(Vec::new()),
        }
    }

    /// Each zombie holds a pid slot against the user's process limit until its reaper waits.
    fn reap_adopted(&mut self, owed: Option<i32>) -> io::Result<Option<Instant>> {
        let Some(children) = self.children.as_deref_mut() else {
            return Ok(None);
        };
        children.reap_ended(owed)?;
        Ok(Some(Instant::now() + REAP_INTERVAL))
    }
}

/// How often a job worker reaps the adopted descendants that have ended.
const REAP_INTERVAL: Duration = Duration::from_secs(1);

/// Reap once. The worker retains the terminal answer for every later request.
fn status_result(pid: i32) -> Value {
    let running = json!({"running": true, "returncode": null});
    match wait::reap(pid) {
        Ok(WaitStatus::StillAlive) => running,
        Ok(status) => match crate::wait_code(status) {
            Some(code) => json!({"running": false, "returncode": code}),
            None => running,
        },
        Err(e) => json!({"running": false, "returncode": null, "error": e.to_string()}),
    }
}

/// Signal only a held child and bound the wait for its exit.
fn stop_result(pid: i32) -> Value {
    // An unreaped child cannot recycle its pid before the signal.
    match wait::observe(pid) {
        Ok(_) => {}
        // ECHILD: a status request already reaped it, which is the state
        // stop is asking for. Its code went out with that answer.
        Err(nix::errno::Errno::ECHILD) => {
            return json!({"stopped": true, "returncode": null});
        }
        Err(e) => return json!({"stopped": false, "error": e.to_string()}),
    }
    let signal = wait::kill(pid);
    let deadline = Instant::now() + crate::STOP_TIMEOUT;
    loop {
        match wait::reap(pid) {
            Ok(WaitStatus::StillAlive) => {}
            Ok(status) => {
                return json!({"stopped": true, "returncode": crate::wait_code(status)});
            }
            Err(e) => return json!({"stopped": false, "error": e.to_string()}),
        }
        if Instant::now() >= deadline {
            return json!({"stopped": false, "error": unconfirmed(pid, signal)});
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn reap_within(child: &mut Child, deadline: Instant) -> io::Result<Option<ExitStatus>> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Name why a signalled command can still run after the bounded wait.
fn unconfirmed(pid: i32, signal: nix::Result<()>) -> String {
    match signal {
        Ok(()) => format!("pid {pid} did not exit within 5s of SIGKILL"),
        Err(e) => format!("pid {pid} did not exit within 5s: SIGKILL failed: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read;
    use std::process::Stdio;

    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};

    use super::*;

    const DENIED_KILL: &str = "AGENT6_TEST_DENIED_KILL";

    /// Re-exec target: kill(2) answers EPERM, as for a command that changed its uid.
    #[test]
    fn denied_kill_worker() {
        if std::env::var_os(DENIED_KILL).is_none() {
            return;
        }
        let mut sleep = Command::new("sleep");
        sleep.arg("60").process_group(0);
        unsafe {
            sleep.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
                Ok(())
            });
        }
        let child = sleep.spawn().unwrap();
        let rules = BTreeMap::from([(libc::SYS_kill, vec![])]);
        let deny = SeccompAction::Errno(libc::EPERM as u32);
        let arch = std::env::consts::ARCH.try_into().unwrap();
        let filter = SeccompFilter::new(rules, SeccompAction::Allow, deny, arch).unwrap();
        let program: BpfProgram = filter.try_into().unwrap();
        assert_eq!(
            unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) },
            0
        );
        seccompiler::apply_filter(&program).unwrap();
        let mut owner = Owner {
            children: None,
            clear_capabilities: false,
        };
        let done = owner.finish(child).unwrap();
        println!("finished status={:?} error={:?}", done.status, done.error);
    }

    #[test]
    fn teardown_of_a_command_it_cannot_signal_ends_and_names_the_signal_error() {
        let mut worker = Command::new(std::env::current_exe().unwrap())
            .args(["denied_kill_worker", "--nocapture"])
            .env(DENIED_KILL, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while worker.try_wait().unwrap().is_none() {
            if Instant::now() > deadline {
                worker.kill().unwrap();
                worker.wait().unwrap();
                panic!("teardown still waits for a command it could not signal");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut out = String::new();
        let mut stdout = worker.stdout.take().unwrap();
        stdout.read_to_string(&mut out).unwrap();
        assert!(out.contains("finished status=None"), "{out}");
        assert!(out.contains("SIGKILL failed: EPERM"), "{out}");
    }
}
