"""Doctor storage probe ownership and cross-platform environment checks."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DOCTOR = ROOT / "scripts/k3-doctor.sh"
GIB = 1024 ** 3


def write_commands(commands_dir, scripts):
    commands_dir.mkdir(exist_ok=True)
    for name, text in scripts.items():
        path = commands_dir / name
        path.write_text(text)
        path.chmod(0o755)


def mock_cc_with_probe(probe_lines=None, fail_openmp=False, require_static=False):
    """Return a mock `cc` script that optionally compiles a dummy mem_probe script."""
    if fail_openmp:
        omp_block = (
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in *omp_probe.c) exit 1 ;; esac\n"
            "done\n"
        )
        if require_static:
            omp_block = (
                "saw_omp=0; saw_static=0\n"
                "for arg in \"$@\"; do\n"
                "  case \"$arg\" in *omp_probe.c) saw_omp=1 ;; -static) saw_static=1 ;; esac\n"
                "done\n"
                "[ \"$saw_omp\" = 1 ] && [ \"$saw_static\" = 1 ] && exit 1\n"
            )
    else:
        omp_block = ""

    probe_block = ""
    if probe_lines is not None:
        body = "\\n".join(probe_lines)
        probe_block = (
            "saw_mem=0; out=\"\"\n"
            "prev=\"\"\n"
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in *mem_probe.c) saw_mem=1 ;; esac\n"
            "  [ \"$prev\" = -o ] && out=\"$arg\"\n"
            "  prev=\"$arg\"\n"
            "done\n"
            "if [ \"$saw_mem\" = 1 ] && [ -n \"$out\" ]; then\n"
            "  cat > \"$out\" <<'PROBE_EOF'\n"
            "#!/bin/sh\n"
            f"printf '{body}\\n'\n"
            "PROBE_EOF\n"
            "  chmod +x \"$out\"\n"
            "fi\n"
        )

    return (
        "#!/bin/sh\n"
        "if [ \"$1\" = --version ]; then echo 'mock-cc 1.0'; exit 0; fi\n"
        + omp_block
        + probe_block
        + "exit 0\n"
    )


def fast_probe_mocks(
    uname_s="Linux",
    uname_m="x86_64",
    dd_style="gnu",
    probe_lines=None,
    fail_openmp=False,
    require_static=False,
):
    if dd_style == "bsd":
        dd_rate = (
            "echo '2147483648 bytes transferred in 0.858993 secs (2500000000 bytes/sec)' >&2\n"
            "exit 0\n"
        )
    else:
        dd_rate = "echo '1 bytes copied, 1 s, 1 MB/s' >&2\nexit 0\n"
    return {
        "uname": (
            "#!/bin/sh\n"
            f"case \"$1\" in -m) echo '{uname_m}' ;; *) echo '{uname_s}' ;; esac\n"
        ),
        "cc": mock_cc_with_probe(probe_lines, fail_openmp, require_static),
        "make": "#!/bin/sh\necho 'GNU Make 4.4'\n",
        "python3": "#!/bin/sh\necho 'Python 3.12.0'\n",
        "getconf": "#!/bin/sh\necho 8\n",
        "sync": "#!/bin/sh\nexit 0\n",
        "df": (
            "#!/bin/sh\n"
            "for a in \"$@\"; do [ \"$a\" = -BG ] && exit 1; done\n"
            "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
            "echo '/dev/disk0 1000000000 100000000 62404280 19% /'\n"
        ),
        "dd": (
            "#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in of=*) output=${arg#of=};; esac\n"
            "done\n"
            "if [ \"$output\" != /dev/null ]; then\n"
            "  printf probe > \"$output\"\n"
            "  exit 0\n"
            "fi\n"
            + dd_rate
        ),
    }


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "POSIX bash required")
class DoctorProbe(unittest.TestCase):
    def run_doctor(self, target, commands_dir, extra_env=None, keep_host_toolchain=False):
        # Parent `make CC=gcc test` exports CC/OMP_PREFIX into child recipes, which
        # would bypass `commands/cc` in mocked runs and invoke the real host compiler.
        ambient = () if keep_host_toolchain else ("CC", "OMP_PREFIX", "NUMBER_OF_PROCESSORS")
        env = {k: v for k, v in os.environ.items() if k not in ambient}
        env["PATH"] = f"{commands_dir}{os.pathsep}{os.environ['PATH']}"
        if extra_env:
            env.update(extra_env)
        args = ["bash", str(DOCTOR)]
        if target is not None:
            args.append(str(target))
        return subprocess.run(args, env=env, capture_output=True, text=True, check=False)

    def test_probe_preserves_existing_file_and_cleans_its_own(self):
        for mode in ("success", "writefail", "readfail", "badmetrics", "reservefail", "terminate"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target, commands = root / "model", root / "commands"
                target.mkdir()
                sentinel = target / ".k3_doctor_probe"
                sentinel.write_text("caller data")
                scripts = {
                    "uname": "#!/bin/sh\necho Linux\n",
                    "cc": mock_cc_with_probe(),
                    "sync": "#!/bin/sh\nexit 0\n",
                    "dd": "#!/bin/sh\nfor arg in \"$@\"; do\n"
                          "case \"$arg\" in of=*) output=${arg#of=};; esac\ndone\n"
                          "if [ \"$output\" != /dev/null ]; then\n"
                          "  printf probe > \"$output\"\n"
                          + ("  kill -TERM \"$PPID\"\n" if mode == "terminate" else "")
                          + ("  exit 1\n" if mode == "writefail" else "  exit 0\n")
                          + "fi\n"
                          + ("exit 1\n" if mode == "readfail" else
                             "echo 'unparseable rate' >&2\nexit 0\n" if mode == "badmetrics" else
                             "echo '1 bytes copied, 1 s, 1 MB/s' >&2\nexit 0\n"),
                }
                if mode == "reservefail":
                    scripts["mktemp"] = "#!/bin/sh\nexit 1\n"
                write_commands(commands, scripts)
                result = self.run_doctor(target, commands)
                self.assertEqual(result.returncode, 143 if mode == "terminate" else 0,
                                 result.stdout + result.stderr)
                if mode == "readfail":
                    self.assertIn("could not read the probe", result.stdout)
                    self.assertNotIn("sequential read:", result.stdout)
                if mode == "writefail":
                    self.assertIn("could not write a probe", result.stdout)
                if mode == "badmetrics":
                    self.assertIn("could not parse", result.stdout)
                    self.assertNotIn("sequential read:", result.stdout)
                self.assertEqual(sentinel.read_text(), "caller data")
                self.assertEqual(list(target.iterdir()), [sentinel])

    def test_live_host_toolchain_and_sysmem_probe(self):
        compilers = [c for c in (os.environ.get("CC"), "cc", "gcc", "clang") if c]
        if not any(shutil.which(c) for c in compilers):
            self.skipTest("no host C compiler")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, commands = root / "model", root / "commands"
            target.mkdir()
            write_commands(
                commands,
                {
                    "sync": "#!/bin/sh\nexit 0\n",
                    "dd": (
                        "#!/bin/sh\n"
                        "for arg in \"$@\"; do\n"
                        "  case \"$arg\" in of=*) output=${arg#of=};; esac\n"
                        "done\n"
                        "if [ \"$output\" != /dev/null ]; then printf probe > \"$output\"; exit 0; fi\n"
                        "echo '1 bytes copied, 1 s, 1 MB/s' >&2\nexit 0\n"
                    ),
                },
            )
            res = self.run_doctor(target, commands, keep_host_toolchain=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("OpenMP:", res.stdout)
            self.assertIn("total:", res.stdout)
            self.assertIn("available:", res.stdout)
            self.assertIn("sequential read: 1 MB/s", res.stdout)

    def test_darwin_arm64_openmp_neon_bsd_dd_and_shell_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, commands, omp = root / "model", root / "commands", root / "omp"
            target.mkdir()
            (omp / "include").mkdir(parents=True)
            (omp / "include/omp.h").write_text("/* omp */\n")
            scripts = fast_probe_mocks("Darwin", "arm64", dd_style="bsd")
            scripts["sysctl"] = (
                "#!/bin/sh\n"
                "case \"$2\" in\n"
                "  hw.memsize) echo 17179869184 ;;\n"
                "  hw.ncpu) echo 8 ;;\n"
                "  *) echo 0 ;;\n"
                "esac\n"
            )
            # (200000 + 20000 + 220000 + 18752) * 16384 = 7516192768 B = 7 GiB.
            scripts["vm_stat"] = (
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                "Pages free:                               200000.\n"
                "Pages speculative:                         20000.\n"
                "Pages inactive:                           220000.\n"
                "Pages purgeable:                           18752.\n"
                "EOF\n"
            )
            scripts["brew"] = "#!/bin/sh\nexit 1\n"
            write_commands(commands, scripts)

            ok = self.run_doctor(target, commands, {"OMP_PREFIX": str(omp)})
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn(f"OpenMP: {omp}", ok.stdout)
            self.assertIn("NEON: present", ok.stdout)
            self.assertNotIn("AVX2", ok.stdout)
            self.assertIn("total: 16 GB, available: 7 GB", ok.stdout)
            self.assertIn("59 GB", ok.stdout)
            self.assertIn("sequential read: 2.50 GB/s", ok.stdout)
            self.assertIn("recommended preset: --preset ultra", ok.stdout)
            self.assertIn("--gen 1", ok.stdout)
            self.assertNotIn("--incremental", ok.stdout)

            missing = self.run_doctor(target, commands, {"OMP_PREFIX": str(root / "missing-omp")})
            self.assertEqual(missing.returncode, 1, missing.stdout + missing.stderr)
            self.assertIn("libomp not found", missing.stdout)

            scripts["cc"] = mock_cc_with_probe(fail_openmp=True)
            write_commands(commands, scripts)
            bad_link = self.run_doctor(target, commands, {"OMP_PREFIX": str(omp)})
            self.assertEqual(bad_link.returncode, 1, bad_link.stdout + bad_link.stderr)
            self.assertIn("OpenMP compile/link failed", bad_link.stdout)

    def test_windows_msys_refusal_and_mingw_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, commands = root / "model", root / "commands"
            target.mkdir()
            write_commands(commands, fast_probe_mocks("MSYS_NT-10.0-26200", "x86_64"))
            msys = self.run_doctor(target, commands)
            self.assertEqual(msys.returncode, 1)
            self.assertIn("MSYS2 MinGW x64", msys.stderr)

            probe = [
                "known=1",
                "malformed=0",
                f"total={24 * GIB}",
                f"avail={7 * GIB}",
                f"host={7 * GIB}",
                "cgroup=-1",
                "cgroup_v=0",
                "limit_path=",
                "detail=",
            ]
            write_commands(
                commands,
                fast_probe_mocks("MINGW64_NT-10.0-26200", "x86_64", probe_lines=probe),
            )
            mingw = self.run_doctor(target, commands)
            self.assertEqual(mingw.returncode, 0, mingw.stdout + mingw.stderr)
            self.assertIn("OpenMP: present", mingw.stdout)
            self.assertIn("total: 24 GB, available: 7 GB", mingw.stdout)
            self.assertIn("recommended preset: --preset ultra", mingw.stdout)

            write_commands(
                commands,
                fast_probe_mocks(
                    "MINGW64_NT-10.0-26200",
                    "x86_64",
                    probe_lines=probe,
                    fail_openmp=True,
                    require_static=True,
                ),
            )
            no_gomp = self.run_doctor(target, commands)
            self.assertEqual(no_gomp.returncode, 1, no_gomp.stdout + no_gomp.stderr)
            self.assertIn("mingw-w64-x86_64-libgomp", no_gomp.stdout)

    def test_linux_arm64_rungs_and_cgroup_probe_states(self):
        cases = [
            (5, None, "under 6 GB available"),
            (7, "ultra", "--preset ultra"),
            (12, "laptop", "--preset laptop"),
        ]
        for avail_gb, preset, marker in cases:
            with self.subTest(avail_gb=avail_gb), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target, commands = root / "model", root / "commands"
                target.mkdir()
                probe = [
                    "known=1",
                    "malformed=0",
                    f"total={16 * GIB}",
                    f"avail={avail_gb * GIB}",
                    f"host={avail_gb * GIB}",
                    "cgroup=-1",
                    "cgroup_v=0",
                    "limit_path=",
                    "detail=",
                ]
                write_commands(commands, fast_probe_mocks("Linux", "aarch64", probe_lines=probe))
                res = self.run_doctor(target, commands)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("NEON: present", res.stdout)
                self.assertNotIn("AVX2", res.stdout)
                self.assertIn(marker, res.stdout)
                if preset is None:
                    self.assertIn("~6 GB of RAM", res.stdout)
                    self.assertIn("make test", res.stdout)
                elif preset == "ultra":
                    self.assertIn("--gen 1", res.stdout)
                    self.assertNotIn("--incremental", res.stdout)
                else:
                    self.assertIn("--gen 8 --incremental", res.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, commands = root / "model", root / "commands"
            target.mkdir()

            cg_v2 = [
                "known=1",
                "malformed=0",
                f"total={128 * GIB}",
                f"avail={7 * GIB}",
                f"host={128 * GIB}",
                f"cgroup={7 * GIB}",
                "cgroup_v=2",
                "limit_path=/sys/fs/cgroup/user.slice/memory.max",
                "detail=",
            ]
            write_commands(commands, fast_probe_mocks("Linux", "x86_64", probe_lines=cg_v2))
            r_v2 = self.run_doctor(target, commands)
            self.assertEqual(r_v2.returncode, 0, r_v2.stdout + r_v2.stderr)
            self.assertIn(
                "available: 7 GB (capped by cgroup v2 at /sys/fs/cgroup/user.slice/memory.max; host 128 GB)",
                r_v2.stdout,
            )
            self.assertIn("recommended preset: --preset ultra", r_v2.stdout)

            cg_v1 = [
                "known=1",
                "malformed=0",
                f"total={128 * GIB}",
                f"avail={12 * GIB}",
                f"host={128 * GIB}",
                f"cgroup={12 * GIB}",
                "cgroup_v=1",
                "limit_path=/sys/fs/cgroup/memory/foo/memory.limit_in_bytes",
                "detail=",
            ]
            write_commands(commands, fast_probe_mocks("Linux", "x86_64", probe_lines=cg_v1))
            r_v1 = self.run_doctor(target, commands)
            self.assertEqual(r_v1.returncode, 0, r_v1.stdout + r_v1.stderr)
            self.assertIn(
                "available: 12 GB (capped by cgroup v1 at /sys/fs/cgroup/memory/foo/memory.limit_in_bytes; host 128 GB)",
                r_v1.stdout,
            )
            self.assertIn("recommended preset: --preset laptop", r_v1.stdout)

            malformed = [
                "known=1",
                "malformed=1",
                f"total={128 * GIB}",
                "avail=0",
                f"host={128 * GIB}",
                "cgroup=-1",
                "cgroup_v=0",
                "limit_path=",
                "detail=/sys/fs/cgroup/memory.max holds garbage",
            ]
            write_commands(commands, fast_probe_mocks("Linux", "x86_64", probe_lines=malformed))
            r_bad = self.run_doctor(target, commands)
            self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
            self.assertIn("FAIL", r_bad.stdout)
            self.assertIn("holds garbage", r_bad.stdout)

            # Unreadable /proc/meminfo under an unlimited cgroup v2 must not claim a cgroup cap.
            unknown_unlimited = [
                "known=0",
                "malformed=0",
                "total=0",
                "avail=0",
                "host=-1",
                "cgroup=-1",
                "cgroup_v=2",
                "limit_path=",
                "detail=",
            ]
            write_commands(
                commands, fast_probe_mocks("Linux", "x86_64", probe_lines=unknown_unlimited)
            )
            r_unl = self.run_doctor(target, commands)
            self.assertEqual(r_unl.returncode, 0, r_unl.stdout + r_unl.stderr)
            self.assertNotIn("capped by cgroup", r_unl.stdout)

    def test_parent_make_cc_isolation_and_explicit_cc_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, commands = root / "model", root / "commands"
            target.mkdir()
            scripts = fast_probe_mocks("Linux", "x86_64")
            write_commands(commands, scripts)

            with patch.dict(os.environ, {"CC": "clang", "OMP_PREFIX": "/nonexistent/omp"}):
                isolated = self.run_doctor(target, commands)
            self.assertEqual(isolated.returncode, 0, isolated.stdout + isolated.stderr)
            self.assertIn("C compiler: mock-cc 1.0", isolated.stdout)

            scripts["cc"] = "#!/bin/sh\nexit 1\n"
            scripts["custom-cc"] = mock_cc_with_probe().replace("mock-cc 1.0", "custom-cc 2.0")
            write_commands(commands, scripts)
            override = self.run_doctor(target, commands, {"CC": "custom-cc"})
            self.assertEqual(override.returncode, 0, override.stdout + override.stderr)
            self.assertIn("C compiler: custom-cc 2.0", override.stdout)


if __name__ == "__main__":
    unittest.main()
