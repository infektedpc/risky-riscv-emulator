# SPDX-License-Identifier: Apache-2.0
"""RISCOF DUT plugin for risky (rv64-emu).

Based on the RISCOF `pluginTemplate` (see the `riscof` package's
Templates/setup/model/riscof_model.py). Compiles each architectural
test with the RISC-V GCC and runs it under rv64-emu in system mode:
the test writes its pass/fail word to the `tohost` symbol (the
RISCOF-era `rvmodel_macros.h` in env/ defines RVMODEL_HALT that
way), rv64-emu stops on the tohost write, and --sig-dump writes the
`begin_signature`..`end_signature` region to the .signature file
RISCOF compares against the reference model's.

Status (Stage 2, 2026-12-10): the plugin, env, config, and YAMLs are
written, and the two mechanisms it relies on are verified — the
--tohost protocol (riscv-tests, 210/237) and --sig-dump (a probe ELF
that writes a known pattern and dumps it byte-exact). A full RISCOF
run has NOT been exercised, because upstream riscv-arch-test has
moved to the ACT4 Framework and no longer ships a RISCOF-era suite
(no testlist.yaml, no model_test.h). To run this plugin you need a
pre-ACT4 riscv-arch-test checkout (or the old riscv-test-suite) as
the suite and a Sail reference model as the base plugin. See
tests/riscof/README.md and tests/act4/ for the forward path.
"""

import logging
import os
import shutil
import subprocess

import riscof.utils as utils
from riscof.pluginTemplate import pluginTemplate

logger = logging.getLogger(__name__)


class risky(pluginTemplate):
    __model__ = "risky"
    __version__ = "0.1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = kwargs.get("config")
        if config is None:
            print("Please enter input file paths in configuration.")
            raise SystemExit(1)
        self.dut_exe = os.path.join(
            config["PATH"] if "PATH" in config else "", "rv64-emu"
        )
        self.num_jobs = str(config["jobs"] if "jobs" in config else 1)
        self.pluginpath = os.path.abspath(config["pluginpath"])
        self.isa_spec = os.path.abspath(config["ispec"])
        self.platform_spec = os.path.abspath(config["pspec"])
        self.target_run = not (
            "target_run" in config and config["target_run"] == "0"
        )

    def initialise(self, suite, work_dir, archtest_env):
        self.work_dir = work_dir
        self.suite_dir = suite
        # The xPack toolchain ships riscv-none-elf-*; the runner's
        # tcbin symlinks provide the riscv64-unknown-elf-* names
        # (see tests/differential/fetch-toolchain.sh).
        self.compile_cmd = (
            "riscv{1}-unknown-elf-gcc -march={0} "
            "-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles -g "
            "-T " + self.pluginpath + "/env/link.ld "
            "-I " + self.pluginpath + "/env/ "
            "-I " + archtest_env + " {2} -o {3} {4}"
        )

    def build(self, isa_yaml, platform_yaml):
        ispec = utils.load_yaml(isa_yaml)["hart0"]
        self.xlen = "64" if 64 in ispec["supported_xlen"] else "32"
        self.isa = "rv" + self.xlen
        for ext in "imafdc":
            if ext.upper() in ispec["ISA"]:
                self.isa += ext
        self.compile_cmd += " -mabi=" + (
            "lp64 " if 64 in ispec["supported_xlen"] else "ilp32 "
        )
        for tool in ("gcc", "objdump", "nm"):
            exe = f"riscv{self.xlen}-unknown-elf-{tool}"
            if shutil.which(exe) is None:
                logger.error(f"{exe}: executable not found. Run "
                             "tests/differential/fetch-toolchain.sh and "
                             "put its bin/ and tcbin/ on PATH.")
                raise SystemExit(1)
        if shutil.which(self.dut_exe) is None:
            logger.error(f"{self.dut_exe}: rv64-emu not found. "
                         "Build it with cargo build -p rv-cli and set PATH "
                         "in config.ini.")
            raise SystemExit(1)

    def _sym(self, elf, name):
        """Address of `name` in `elf` via nm, or None."""
        out = subprocess.run(
            ["riscv64-unknown-elf-nm", elf],
            capture_output=True, text=True, check=False,
        )
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[2] == name:
                return int(parts[0], 16)
        return None

    def runTests(self, testList):
        if os.path.exists(self.work_dir + "/Makefile." + self.name[:-1]):
            os.remove(self.work_dir + "/Makefile." + self.name[:-1])
        make = utils.makeUtil(
            makefilePath=os.path.join(self.work_dir, "Makefile." + self.name[:-1])
        )
        make.makeCommand = "make -k -j" + self.num_jobs

        for testname in testList:
            testentry = testList[testname]
            test = testentry["test_path"]
            test_dir = testentry["work_dir"]
            elf = "my.elf"
            sig_file = os.path.join(test_dir, self.name[:-1] + ".signature")
            compile_macros = " -D" + " -D".join(testentry["macros"])
            cmd = self.compile_cmd.format(
                testentry["isa"].lower(), self.xlen, test, elf, compile_macros
            )
            if self.target_run:
                # The run is two steps: nm finds the tohost and
                # signature addresses, then rv64-emu stops on the
                # tohost write and dumps the signature region.
                # (A shell wrapper does the nm lookups; see
                # tests/riscof/run-one.sh for the same command
                # outside the makefile.)
                simcmd = (
                    f"sh {self.pluginpath}/run-one.sh {self.dut_exe} "
                    f"{elf} {sig_file}"
                )
            else:
                simcmd = 'echo "NO RUN"'
            execute = "@cd {0}; {1}; {2};".format(test_dir, cmd, simcmd)
            make.add_target(execute)

        make.execute_all(self.work_dir)
        if not self.target_run:
            raise SystemExit(0)
