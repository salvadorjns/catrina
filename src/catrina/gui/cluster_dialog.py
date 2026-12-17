"""CATRINA on a cluster: the window that writes every command needed to use a cluster as CATRINA's brain.

Pick the cluster (Nibi, Miztli, any Slurm / LSF / PBS cluster), the resources (cores, RAM, time, account,
queue), the input file and any number of calculations from the whole catalog (or the QTAIM run configured in
the Run dialog).  The window shows the bash commands to install CATRINA once on the cluster, to copy the input,
to submit every calculation with catrina-submit, to watch the jobs and to bring the results back.  The commands
can be copied, saved as a .sh file, or run from here (on the cluster itself, or through ssh).
"""
from __future__ import annotations

import shlex
import sys
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

CLUSTERS = [
    ("nibi", "Nibi (Alliance Canada, Slurm)", "nibi.alliancecan.ca", "$HOME/catrina-cluster"),
    ("miztli", "Miztli (UNAM, LSF)", "", "$HOME/catrina-cluster"),
    ("slurm", "Any Slurm cluster", "", "$HOME/catrina-cluster"),
    ("lsf", "Any LSF cluster", "", "$HOME/catrina-cluster"),
    ("pbs", "Any PBS / Torque cluster", "", "$HOME/catrina-cluster"),
    ("local", "This computer (no scheduler)", "", ""),
]
CLUSTER_INSTALLER = "CATRINA_v1.0_cluster.sh"


def calculation_command(calc, input_name, values=None):
    """[program, args...] of a catalog calculation for one input file (default options of its form)."""
    from catrina import calculations as K
    v = K.defaults(calc)
    v.update(values or {})
    for f in calc.fields:
        if f.key in ("structure", "file") and f.kind in ("file", "structure"):
            v[f.key] = input_name
    return [calc.program] + [str(a) for a in K.build_argv(calc, v)]


def submit_line(cmd, *, cluster, account, queue, cores, memory_gb, walltime, email="", name=""):
    a = ["catrina-submit", "--cluster", cluster, "--cores", str(cores)]
    if memory_gb:
        a += ["--memory", f"{memory_gb:g}GB"]
    if walltime:
        a += ["--time", walltime]
    if account:
        a += ["--account", account]
    if queue:
        a += ["--queue", queue]
    if email:
        a += ["--email", email]
    if name:
        a += ["--name", name]
    return " ".join(shlex.quote(x) for x in a) + " -- " + " ".join(shlex.quote(x) for x in cmd)


def _local_program(prog):
    """How to start a CATRINA program on this computer, also when its bin folder is not on PATH."""
    exe = shutil.which(prog)
    if exe:
        return shlex.quote(exe)
    here = Path(sys.executable).resolve().parents[1].parent / "bin" / prog      # portable bundle: <home>/bin
    if here.exists():
        return shlex.quote(str(here))
    return " ".join(shlex.quote(x) for x in [sys.executable, "-X", "utf8", "-m", "catrina.programs", prog])


def script_text(*, cluster, host, prefix, account, queue, cores, memory_gb, walltime, email, input_path, commands,
                folder, submit_only=False):
    """The complete bash recipe shown in the window."""
    inp = Path(input_path).name if input_path else "molecule.gbw"
    L = ["#!/bin/bash", "# CATRINA on a cluster - commands written by the CATRINA window 'CATRINA on a cluster'", ""]
    remote = bool(host) and cluster != "local"
    if submit_only:
        L += ["set -e"]
        if remote:
            L += [f"ssh {host} 'mkdir -p {folder}'", f"scp {shlex.quote(str(input_path or inp))} {host}:{folder}/"]
    elif cluster != "local":
        L += ["# ---- 1. once: CATRINA-cluster (its own Python, libraries and binaries; no root, no modules) ----"]
        if remote:
            L += [f"bash {CLUSTER_INSTALLER} --pack            # here: builds catrina-cluster/ and catrina-cluster.tar.gz",
                  f"scp catrina-cluster.tar.gz {host}:",
                  f"ssh {host} 'tar xzf catrina-cluster.tar.gz && "
                  f"echo \"source {prefix}/catrina-env.sh\" >> ~/.bashrc'"]
        else:
            L += [f"bash {CLUSTER_INSTALLER} --dir {prefix}    # on the login node (needs internet)",
                  f"echo 'source {prefix}/catrina-env.sh' >> ~/.bashrc", f"source {prefix}/catrina-env.sh"]
        L += ["", "# ---- 2. copy the input to the cluster ----"]
        if remote:
            L += [f"ssh {host} 'mkdir -p {folder}'", f"scp {shlex.quote(str(input_path or inp))} {host}:{folder}/"]
        else:
            L += [f"mkdir -p {folder} && cp {shlex.quote(str(input_path or inp))} {folder}/ && cd {folder}"]
        if cluster == "miztli":
            L += ["# Miztli: jobs can only use $TMPU; catrina-submit stages the files there and copies the "
                  "results back"]
        L += ["", "# ---- 3. submit (one job per calculation; CATRINA reads the cores and the memory you ask for) ----"]
    elif not submit_only:
        L += ["# ---- run here, one calculation after the other ----"]
    for i, cmd in enumerate(commands, 1):
        name = f"{Path(inp).stem}_{i:02d}_{cmd[0].replace('catrina-', '')}"
        line = submit_line(cmd, cluster=cluster, account=account, queue=queue, cores=cores, memory_gb=memory_gb,
                           walltime=walltime, email=email, name=name) if cluster != "local" else \
            " ".join(shlex.quote(x) for x in cmd) + (f" --nprocs {cores}" if cmd[0] in ("catrina-engine", "catrina-scf") else "") \
            + (f" --memory {memory_gb:g}GB" if memory_gb and cmd[0] in ("catrina-engine", "catrina-scf") else "")
        if remote:
            line = f"ssh {host} 'source {prefix}/catrina-env.sh && cd {folder} && {line}'"
        elif submit_only and line.startswith("catrina-"):
            line = _local_program(line.split()[0]) + line[len(line.split()[0]):]
        L.append(line)
    if cluster != "local" and not submit_only:
        st = {"slurm": "squeue -u $USER", "lsf": "bjobs", "pbs": "qstat -u $USER"}
        sched = {"nibi": "slurm", "miztli": "lsf"}.get(cluster, cluster)
        L += ["", "# ---- 4. watch the jobs ----", (f"ssh {host} '{st[sched]}'" if remote else st[sched]),
              "#   or, for one job:  catrina-submit <name>.cjob --status   (--cancel to stop it)",
              "", "# ---- 5. bring the results back ----"]
        L.append(f"scp -r {host}:{folder} ./" if remote else "# the results are written next to the input")
    return "\n".join(L) + "\n"


class ClusterDialog(QDialog):
    def __init__(self, parent=None, files=None, options=None):
        super().__init__(parent)
        self.setWindowTitle("CATRINA on a cluster")
        self.resize(1100, 760)
        self._run_options = options
        v = QVBoxLayout(self)
        intro = QLabel("Use a cluster (Nibi, Miztli, any Slurm / LSF / PBS cluster) as CATRINA's brain: install the "
                       "CATRINA-cluster there once, then send it any calculation with a single command. This window "
                       "writes every command for you.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        sp = QSplitter(Qt.Horizontal); v.addWidget(sp, 1)
        left = QWidget(); lf = QVBoxLayout(left); lf.setContentsMargins(0, 0, 0, 0)
        g1 = QGroupBox("Cluster and resources"); f1 = QFormLayout(g1)
        self.cluster = QComboBox()
        for k, lab, host, pre in CLUSTERS:
            self.cluster.addItem(lab, (k, host, pre))
        f1.addRow("Cluster", self.cluster)
        self.host = QLineEdit(); self.host.setPlaceholderText("user@nibi.alliancecan.ca (empty: you are on the cluster)")
        f1.addRow("Log in as", self.host)
        self.prefix = QLineEdit("$HOME/catrina-cluster"); f1.addRow("CATRINA folder there", self.prefix)
        self.folder = QLineEdit(""); self.folder.setPlaceholderText("folder of the job, e.g. $SCRATCH/al3")
        f1.addRow("Job folder", self.folder)
        self.account = QLineEdit(); self.account.setPlaceholderText("def-yourPI (Alliance Canada)")
        f1.addRow("Account", self.account)
        self.queue = QLineEdit(); self.queue.setPlaceholderText("q_hpc (Miztli) / partition (optional on Slurm)")
        f1.addRow("Queue / partition", self.queue)
        self.cores = QSpinBox(); self.cores.setRange(1, 1024); self.cores.setValue(16); f1.addRow("Cores", self.cores)
        self.ram = QDoubleSpinBox(); self.ram.setRange(0, 8192); self.ram.setDecimals(0); self.ram.setValue(64)
        self.ram.setSuffix(" GB"); self.ram.setSpecialValueText("2 GB per core"); f1.addRow("RAM", self.ram)
        self.walltime = QLineEdit("24:00:00"); f1.addRow("Time limit", self.walltime)
        self.email = QLineEdit(); self.email.setPlaceholderText("optional: e-mail when the job ends")
        f1.addRow("E-mail", self.email)
        lf.addWidget(g1)
        g2 = QGroupBox("What to compute"); f2 = QVBoxLayout(g2)
        row = QHBoxLayout()
        self.input = QLineEdit((files or [""])[0] if files else "")
        self.input.setPlaceholderText("input file (.gbw, .xyz, .molden, .fchk, ...)")
        b = QPushButton("…"); b.setFixedWidth(32); b.clicked.connect(self._pick)
        row.addWidget(self.input, 1); row.addWidget(b); f2.addLayout(row)
        self.calcs = QListWidget()
        from catrina import calculations as K
        if options is not None:
            it = QListWidgetItem("QTAIM run configured in the Run dialog (catrina-engine)")
            it.setData(Qt.UserRole, "__run__"); it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked); self.calcs.addItem(it)
        for key, title, desc, colour, calcs in K.by_category():
            for c in calcs:
                if not c.program or c.program in ("catrina-view", "catrina-plot"):
                    continue
                it = QListWidgetItem(f"{title}: {c.title}   [{c.program}]")
                it.setToolTip(c.summary); it.setData(Qt.UserRole, c.id)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if (options is None and c.id == "scf-energy") else Qt.Unchecked)
                self.calcs.addItem(it)
        f2.addWidget(QLabel("Calculations (each one becomes one job):"))
        f2.addWidget(self.calcs, 1)
        rb = QHBoxLayout()
        ba = QPushButton("All"); ba.clicked.connect(lambda: self._check_all(True))
        bn = QPushButton("None"); bn.clicked.connect(lambda: self._check_all(False))
        rb.addWidget(ba); rb.addWidget(bn); rb.addStretch(1); f2.addLayout(rb)
        lf.addWidget(g2, 1)
        sp.addWidget(left)
        right = QWidget(); rf = QVBoxLayout(right); rf.setContentsMargins(0, 0, 0, 0)
        rf.addWidget(QLabel("Commands (bash):"))
        self.text = QPlainTextEdit(); self.text.setReadOnly(True); self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = QFont("Monospace"); f.setStyleHint(QFont.TypeWriter); self.text.setFont(f)
        rf.addWidget(self.text, 1)
        sp.addWidget(right); sp.setSizes([430, 670])
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        self.copy_button = bb.addButton("Copy", QDialogButtonBox.ActionRole)
        self.save_button = bb.addButton("Save as .sh…", QDialogButtonBox.ActionRole)
        self.run_button = bb.addButton("Submit now", QDialogButtonBox.ActionRole)
        self.copy_button.clicked.connect(self.copy)
        self.save_button.clicked.connect(self.save)
        self.run_button.clicked.connect(self.submit_now)
        bb.rejected.connect(self.reject); bb.accepted.connect(self.accept)
        v.addWidget(bb)
        for w in (self.host, self.prefix, self.folder, self.account, self.queue, self.walltime, self.email, self.input):
            w.textChanged.connect(self.refresh)
        self.cores.valueChanged.connect(self.refresh); self.ram.valueChanged.connect(self.refresh)
        self.cluster.currentIndexChanged.connect(self._cluster_changed)
        self.calcs.itemChanged.connect(self.refresh)
        if options is not None:
            if getattr(options, "threads", 0):
                self.cores.setValue(int(options.threads))
            if float(getattr(options, "memory_gb", 0) or 0):
                self.ram.setValue(float(options.memory_gb))
        self._cluster_changed()

    # ------------------------------------------------------------------
    def _pick(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Input", "", "All files (*)")
        if fn:
            self.input.setText(fn)

    def _check_all(self, on):
        self.calcs.blockSignals(True)
        for i in range(self.calcs.count()):
            self.calcs.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.calcs.blockSignals(False)
        self.refresh()

    _AUTO = {"nibi": ("$SCRATCH/catrina", ""), "miztli": ("$TMPU/catrina", "q_htc")}

    def _cluster_changed(self, *a):
        k, host, pre = self.cluster.currentData()
        autos_f = {v[0] for v in self._AUTO.values()} | {"", "catrina_jobs"}
        autos_q = {v[1] for v in self._AUTO.values()} | {""}
        f, q = self._AUTO.get(k, ("catrina_jobs", ""))
        if self.folder.text().strip() in autos_f:
            self.folder.setText(f)
        if self.queue.text().strip() in autos_q:
            self.queue.setText(q)
        self.account.setEnabled(k not in ("lsf", "miztli", "local"))
        if pre:
            self.prefix.setText(pre)
        self.refresh()

    def selected_commands(self):
        from catrina import calculations as K
        inp = Path(self.input.text().strip()).name or "molecule.gbw"
        out = []
        for i in range(self.calcs.count()):
            it = self.calcs.item(i)
            if it.checkState() != Qt.Checked:
                continue
            cid = it.data(Qt.UserRole)
            if cid == "__run__":
                args = [a for a in self._run_options.to_args() if a not in ("--nprocs", "--memory")]
                # drop the values of the removed resource options too (the job's resources replace them)
                clean, skip = [], False
                for a in self._run_options.to_args():
                    if skip:
                        skip = False; continue
                    if a in ("--nprocs", "--memory"):
                        skip = True; continue
                    clean.append(a)
                out.append(["catrina-engine", inp] + clean)
            else:
                out.append(calculation_command({c.id: c for c in K.CALCS}[cid], inp))
        return out

    def script(self, submit_only=False):
        k, host, pre = self.cluster.currentData()
        return script_text(cluster=k, host=self.host.text().strip(), prefix=self.prefix.text().strip() or pre,
                           account=self.account.text().strip() if self.account.isEnabled() else "",
                           queue=self.queue.text().strip(),
                           cores=self.cores.value(), memory_gb=self.ram.value(), walltime=self.walltime.text().strip(),
                           email=self.email.text().strip(), input_path=self.input.text().strip(),
                           commands=self.selected_commands(), folder=self.folder.text().strip() or "catrina_jobs",
                           submit_only=submit_only)

    def refresh(self, *a):
        try:
            self.text.setPlainText(self.script())
        except Exception as exc:
            self.text.setPlainText(f"# cannot write the commands yet: {exc}")

    def copy(self):
        QGuiApplication.clipboard().setText(self.text.toPlainText())

    def save(self, path=None):
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save the commands", "catrina_cluster.sh", "bash (*.sh)")
        if path:
            Path(path).write_text(self.text.toPlainText())
            Path(path).chmod(0o755)
        return path

    def submit_now(self):
        """Submit every selected calculation: on the cluster itself, or through ssh when 'Log in as' is set."""
        k, host, pre = self.cluster.currentData()
        sched = {"nibi": "slurm", "miztli": "lsf"}.get(k, k)
        tool = {"slurm": "sbatch", "lsf": "bsub", "pbs": "qsub", "local": None}[sched]
        hostname = self.host.text().strip()
        if not hostname and tool and shutil.which(tool) is None:
            QMessageBox.information(self, "CATRINA on a cluster",
                                    f"{tool} is not on this computer. Write 'Log in as' (user@host) to submit through "
                                    "ssh, or copy the commands and run them on the cluster.")
            return
        inp = self.input.text().strip()
        if not inp or not Path(inp).exists():
            QMessageBox.warning(self, "CATRINA on a cluster", "Choose an existing input file first.")
            return
        script = Path(inp).with_name("catrina_submit_now.sh")
        script.write_text(self.script(submit_only=True)); script.chmod(0o755)
        p = subprocess.run(["bash", str(script)], cwd=str(Path(inp).parent), capture_output=True, text=True)
        QMessageBox.information(self, "CATRINA on a cluster",
                                (p.stdout + p.stderr)[-3000:] or f"finished with exit code {p.returncode}")
