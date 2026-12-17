#!/usr/bin/env python3
"""Generate ``models/X5_taccap_rs00.urdf`` from the stock X5 model + the TacCap RS00 slave.

Why this exists
---------------
The ARX5 controller's gravity compensation does **not** see an end-effector's
fixed links. ``libsolver.so`` builds two chains and says so at startup::

    Parsed 6 non-fixed joints and 7 segments. Base link: base_link.
    Using eef_link for kinematics and link6 for inverse dynamics.

``inverse_dynamics()`` therefore stops at the child of the last *revolute* joint.
Measured on this SDK (joint vector ``[0, .9, .9, -.6, 0, 0]``, ``X5.urdf``)::

    stock X5                        [0, -1.704, 5.832, 1.360, 0, 0]
    eef_link <= 2.0 kg added        [0, -1.704, 5.832, 1.360, 0, 0]   (no effect)
    2.0 kg fixed link before eef    [0, -1.704, 5.832, 1.360, 0, 0]   (no effect)
    link6 0.700 -> 0.785 kg         [0, -1.873, 6.139, 1.462, 0, 0]   (this is the lever)

So a TacCap URDF that merely hangs links off ``eef_link`` changes nothing about
gravity compensation. The mass properties of everything past the wrist have to be
**merged into ``link6`` itself**, which is what the upstream file already does by
hand::

    <mass value="0.7"/> <!-- X5 Original: 0.581000, AC One: 0.600, Xense Gripper: 0.65-->

This script performs that merge from the description repository's own inertials
instead of a hand-copied number, and moves ``eef_link`` to the TacCap EEF so
FK/IK and the recorded TCP are the fingertips rather than a point 145 mm past
the flange.

Inputs
------
* ``models/X5.urdf`` -- arm chain; everything except link6's inertial, the flange
  joint and the tail is reused verbatim.
* XTac-UMI-Description ``v0.4.1`` -- TacCap RS00 slave URDF. Only the meshes the
  right-hand slave references are vendored under ``models/meshes/taccap_rs00/``
  (~23 MiB); the left-hand set is geometrically identical and is not shipped.

Two numbers are site inputs and cannot be derived from either repository. Both are
constants below and both are restated in the generated URDF:

* ``WRIST_MASS_KG`` -- ARX5 link6 with **no** gripper fitted. The stock 0.7 kg
  entry and its own comment (0.581 X5 original / 0.600 AC One / 0.65 Xense) do not
  say whether a gripper is included, and at 0.7 kg the numbers only line up if it
  is. 0.600 is used per this deployment's AC One wrist; the tensor is the stock one
  scaled by the mass ratio, which is an approximation -- ``--print-mass-properties``
  shows exactly what it moves so it can be checked against the arm.
* ``MOUNT_RPY`` -- the assembly clocking about the tool axis. The TacCap flange is
  Z-out and ARX5's ``link6`` is X-out, hence the 90 deg pitch. The yaw is chosen
  when the gripper is bolted on and decides which side of the wrist the TacCap's
  36.6 mm lateral EEF offset falls on.

Usage::

    python tools/make_taccap_urdf.py            # write models/X5_taccap_rs00.urdf
    python tools/make_taccap_urdf.py --check    # fail if the file is stale
    python tools/make_taccap_urdf.py --print-mass-properties
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
OUT_URDF = MODELS / "X5_taccap_rs00.urdf"
MESH_DIR = "meshes/taccap_rs00"

# TacCap source: XTac-UMI-Description at v0.4.1. Reads the generated (not Xacro)
# URDF, so what gets merged is exactly what shipped -- and it is read from the tag
# rather than the working tree, because `main` no longer carries v0.4.1's
# `ros/taccap_slave_rs00_description/` layout at all. Set ``TACCAP_URDF`` to a
# file path to override.
XTAC_REPO = Path.home() / "XTac-UMI-Description"
XTAC_REF = "v0.4.1"
XTAC_RELPATH = (
    "ros/taccap_slave_rs00_description/urdf/taccap_g1_slave_rs00_right_with_mount.urdf"
)
TACCAP_URDF = Path(os.environ["TACCAP_URDF"]) if os.environ.get("TACCAP_URDF") else None

# ---------------------------------------------------------------------------
# Site inputs
# ---------------------------------------------------------------------------
WRIST_MASS_KG = 0.600
"""ARX5 link6 mass with no gripper fitted (stock comment: 'AC One: 0.600')."""

FLANGE_XYZ = (0.145, 0.0, 0.0)
"""Where the stock X5 gripper mounts: the upstream ``gripper_fixed_joint`` origin."""

MOUNT_RPY = (0.0, math.pi / 2, 0.0)
"""link6 -> TacCap flange. +Z-out TacCap flange on an X-out ARX5 wrist."""

# ---------------------------------------------------------------------------
# Mass properties
# ---------------------------------------------------------------------------


def rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw (R = Rz @ Ry @ Rx)."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass
class Inertial:
    """One rigid body's mass properties, in a stated frame.

    ``inertia`` is about the body's own COM, with the axes of the frame that
    ``com`` is expressed in.
    """

    name: str
    mass: float
    com: np.ndarray
    inertia: np.ndarray

    def in_frame(self, *, rot: np.ndarray | None = None, offset: np.ndarray | None = None) -> Inertial:
        """Re-express in a target frame: ``p_target = rot @ p_self + offset``."""
        rot = np.eye(3) if rot is None else rot
        offset = np.zeros(3) if offset is None else offset
        return Inertial(
            name=self.name,
            mass=self.mass,
            com=rot @ self.com + offset,
            inertia=rot @ self.inertia @ rot.T,
        )


def combine(parts: list[Inertial], name: str) -> Inertial:
    """Parallel-axis sum: several bodies in one shared frame collapse into one."""
    total = sum(p.mass for p in parts)
    com = sum((p.mass * p.com for p in parts), start=np.zeros(3)) / total
    second = sum(
        (p.inertia + p.mass * (np.dot(p.com, p.com) * np.eye(3) - np.outer(p.com, p.com)) for p in parts),
        start=np.zeros((3, 3)),
    )
    inertia = second - total * (np.dot(com, com) * np.eye(3) - np.outer(com, com))
    return Inertial(name=name, mass=total, com=com, inertia=inertia)


def wrist_only() -> Inertial:
    """ARX5 link6 with no gripper: ``WRIST_MASS_KG`` at the stock COM.

    The stock entry is 0.7 kg at COM [0.05435277, 0, 0] with a near-diagonal
    tensor. Same link geometry at a different mass, so the tensor is scaled by the
    mass ratio. The scaling is an approximation, which is why
    ``--print-mass-properties`` prints what it changes.
    """
    stock_mass = 0.700
    stock_inertia = np.array(
        [
            [0.00029, 0.00000, 0.00000],
            [0.00000, 0.00028, -0.00001],
            [0.00000, -0.00001, 0.00045],
        ]
    )
    return Inertial(
        name="X5 link6 (AC One wrist, no gripper)",
        mass=WRIST_MASS_KG,
        com=np.array([0.05435277, 0.0, 0.0]),
        inertia=stock_inertia * (WRIST_MASS_KG / stock_mass),
    )


def _read_taccap_urdf() -> str:
    """The v0.4.1 TacCap slave URDF text.

    Read from the git tag, not the working tree: XTac-UMI-Description's ``main``
    dropped the ``taccap_slave_rs00_description`` ROS package, so a checkout is
    not a reliable source for this file. ``TACCAP_URDF`` (or the environment
    variable of the same name) short-circuits to a plain file.
    """
    if TACCAP_URDF is not None:
        if not TACCAP_URDF.exists():
            raise SystemExit(f"TacCap URDF not found: {TACCAP_URDF}")
        return TACCAP_URDF.read_text()
    if not XTAC_REPO.exists():
        raise SystemExit(f"XTac-UMI-Description not found: {XTAC_REPO}\nClone it or set TACCAP_URDF.")
    try:
        return subprocess.run(
            ["git", "-C", str(XTAC_REPO), "show", f"{XTAC_REF}:{XTAC_RELPATH}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"could not read {XTAC_REF}:{XTAC_RELPATH} from {XTAC_REPO}: {exc.stderr.strip()}"
        ) from exc


def _parse_urdf() -> ET.Element:
    return ET.fromstring(_read_taccap_urdf())


def _mount_offset(root: ET.Element) -> np.ndarray:
    """``taccap_base_link`` origin in ``taccap_mount_link`` -- the adapter thickness."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    joint = joints["taccap_mount_joint"]
    return np.array([float(v) for v in joint.find("origin").get("xyz", "0 0 0").split()])


def taccap_in_mount_frame() -> Inertial:
    """The whole TacCap RS00 slave as one body, in ``taccap_mount_link``.

    Parsed from the shipped URDF rather than retyped, so the merge tracks the
    description repository. Every body hangs off ``taccap_base_link`` (the mount
    root sits directly on the arm face), so one translation resolves the tree.
    Finger inertials are taken at the closed pose, which is the pose that matters
    for gravity.

    The two finger links are revolute, so strictly they are not part of a rigid
    merge. At 0.158 kg each against 0.965 kg total, and with their COM ~50 mm out
    near the jaws, the error from freezing them closed is small but not zero; in
    hand-over-hand lifting the fingers are usually holding something anyway, which
    the payload is expected to cover.
    """
    root = _parse_urdf()
    base_offset = _mount_offset(root)
    mount_link = "taccap_mount_link"

    parts: list[Inertial] = []
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin = inertial.find("origin")
        com = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
        rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
        i = inertial.find("inertia")
        tensor = np.array(
            [
                [float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))],
            ]
        )
        rotation = rpy_to_matrix(rpy)  # URDF inertial rpy orients the tensor
        body = Inertial(
            name=link.get("name"),
            mass=float(inertial.find("mass").get("value")),
            com=com,
            inertia=rotation @ tensor @ rotation.T,
        )
        parts.append(body.in_frame(offset=np.zeros(3) if link.get("name") == mount_link else base_offset))

    return combine(parts, "TacCap RS00 slave")


def taccap_eef_in_mount() -> np.ndarray:
    """``taccap_eef_link`` origin in the mount frame -- the TCP we want."""
    root = _parse_urdf()
    joints = {j.get("name"): j for j in root.findall("joint")}
    joint = joints["taccap_eef_joint"]
    return np.array([float(v) for v in joint.find("origin").get("xyz", "0 0 0").split()]) + _mount_offset(root)


# ---------------------------------------------------------------------------
# XML emission
# ---------------------------------------------------------------------------


def _fmt_inertia(body: Inertial) -> str:
    i, c = body.inertia, body.com
    return f"""        <inertial>
            <origin xyz="{c[0]:.8g} {c[1]:.8g} {c[2]:.8g}" rpy="0 0 0"/>
            <mass value="{body.mass:.6g}"/>
            <inertia ixx="{i[0, 0]:.8g}" ixy="{i[0, 1]:.8g}" ixz="{i[0, 2]:.8g}"
                     iyy="{i[1, 1]:.8g}" iyz="{i[1, 2]:.8g}" izz="{i[2, 2]:.8g}"/>
        </inertial>"""


def _remap_mesh(filename: str) -> str:
    """``../meshes/right/body_link.STL`` -> ``./meshes/taccap_rs00/right/body_link.STL``."""
    match = re.match(r"\.\./meshes/(.*)$", filename)
    if not match:
        raise SystemExit(f"unexpected mesh path in TacCap URDF: {filename}")
    return f"./{MESH_DIR}/{match.group(1)}"


def _taccap_tree() -> str:
    """The TacCap links as visual/collision only, plus their joints.

    No inertials: the mass already lives in ``link6``, because that is the only
    body the SDK's inverse dynamics reaches. Repeating it here would double-count
    for any consumer that walks the whole tree (RViz mass properties, MuJoCo,
    pinocchio, a future gravity model) while still doing nothing for the ARX5
    controller.
    """
    root = _parse_urdf()
    out: list[str] = []

    for link in root.findall("link"):
        name = link.get("name")
        block = [f'    <link name="{name}">']
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                mesh = element.find("geometry/mesh")
                if mesh is None:
                    continue
                origin = element.find("origin")
                xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
                rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
                block += [
                    f"        <{tag}>",
                    f'            <origin xyz="{xyz}" rpy="{rpy}"/>',
                    "            <geometry>",
                    f'                <mesh filename="{_remap_mesh(mesh.get("filename"))}"/>',
                    "            </geometry>",
                    f"        </{tag}>",
                ]
        block.append("    </link>")
        out.append("\n".join(block))

    for joint in root.findall("joint"):
        name = joint.get("name")
        origin = joint.find("origin")
        xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
        rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
        block = [
            f'    <joint name="{name}" type="{joint.get("type")}">',
            f'        <origin xyz="{xyz}" rpy="{rpy}"/>',
            f'        <parent link="{joint.find("parent").get("link")}"/>',
            f'        <child link="{joint.find("child").get("link")}"/>',
        ]
        axis = joint.find("axis")
        if axis is not None:
            block.append(f'        <axis xyz="{axis.get("xyz")}"/>')
        limit = joint.find("limit")
        if limit is not None:
            attrs = " ".join(
                f'{k}="{limit.get(k)}"' for k in ("lower", "upper", "effort", "velocity") if limit.get(k) is not None
            )
            block.append(f"        <limit {attrs}/>")
        mimic = joint.find("mimic")
        if mimic is not None:
            block.append(
                f'        <mimic joint="{mimic.get("joint")}" '
                f'multiplier="{mimic.get("multiplier")}" offset="{mimic.get("offset", "0")}"/>'
            )
        block.append("    </joint>")
        out.append("\n".join(block))

    return "\n".join(out)


def build() -> str:
    """The whole generated URDF as text."""
    stock = (MODELS / "X5.urdf").read_text()

    taccap_mount = taccap_in_mount_frame()
    mount_rot = rpy_to_matrix(MOUNT_RPY)
    flange = np.array(FLANGE_XYZ)

    # Rotate into the arm flange's orientation, then translate to it. The flange
    # frame below is link6 translated only, so it shares link6's axes.
    taccap_flange = taccap_mount.in_frame(rot=mount_rot, offset=flange)
    merged = combine([wrist_only(), taccap_flange], "X5 link6 + TacCap RS00")
    # EEF in the flange frame: the rotation alone (the flange is at the origin of
    # its own frame), which is what makes the clocking live in MOUNT_RPY only.
    eef_in_flange = mount_rot @ taccap_eef_in_mount()
    eef_in_link6 = eef_in_flange + flange

    # --- surgery on the stock model -----------------------------------------
    # Replace link6 wholesale: same visual/collision, new inertial.
    link6_match = re.search(r'\s*<link name="link6">.*?</link>', stock, flags=re.S)
    if link6_match is None:
        raise SystemExit("could not find <link name=\"link6\"> in X5.urdf")
    new_link6 = f'''
    <link name="link6">
{_fmt_inertia(merged)}
        <!-- VISUAL ONLY: the wrist itself. The merged mass above includes the
             TacCap RS00 slave, because libsolver.so's inverse dynamics stops at
             link6 (the child of the last revolute joint). -->
        <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry>
                <mesh filename="./meshes/X5/link6.STL"/>
            </geometry>
            <material name="">
                <color rgba="0.89804 0.91765 0.92941 1"/>
            </material>
        </visual>
        <collision>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry>
                <mesh filename="./meshes/X5/link6.STL"/>
            </geometry>
        </collision>
    </link>'''
    body = stock[: link6_match.start()] + new_link6 + stock[link6_match.end() :]

    # Drop the stock eef_link + gripper_fixed_joint; they are replaced below.
    body = re.sub(r'\s*<link name="eef_link">.*?</link>', "", body, flags=re.S)
    body = re.sub(r'\s*<joint name="gripper_fixed_joint".*?</joint>', "", body, flags=re.S)

    tail = f'''
    <link name="taccap_flange_link"/>

    <joint name="gripper_fixed_joint" type="fixed">
        <origin xyz="{flange[0]:.6g} {flange[1]:.6g} {flange[2]:.6g}" rpy="0 0 0"/>
        <parent link="link6"/>
        <child link="taccap_flange_link"/>
    </joint>

    <joint name="taccap_flange_joint" type="fixed">
        <origin xyz="0 0 0" rpy="{" ".join(f"{v:.10g}" for v in MOUNT_RPY)}"/>
        <parent link="taccap_flange_link"/>
        <child link="taccap_mount_link"/>
    </joint>

{_taccap_tree()}

    <link name="eef_link">
    <inertial>
        <mass value="0.0"/>
        <origin xyz="0.0 0.0 0.0"  rpy="0 0 0"/>
        <inertia ixx="0.0" ixy="0.0" ixz="0.0" iyy="0.0" iyz="0.0" izz="0.0"/>
    </inertial>
    </link>

    <joint name="taccap_eef_attach" type="fixed">
        <origin xyz="{eef_in_flange[0]:.9g} {eef_in_flange[1]:.9g} {eef_in_flange[2]:.9g}" rpy="0 0 0"/>
        <parent link="taccap_flange_link"/>
        <child link="eef_link"/>
    </joint>
</robot>
'''

    body = re.sub(r"\s*</robot>\s*$", "", body)
    header = f'''<?xml version="1.0" encoding="utf-8"?>
<!--
  GENERATED by tools/make_taccap_urdf.py -- do not hand-edit.

  X5 + TacCap RS00 slave (XTac-UMI-Description v0.4.1).

  Mass properties: link6 carries the AC One wrist ({WRIST_MASS_KG:.3f} kg) MERGED
  with the whole TacCap RS00 assembly ({taccap_mount.mass:.3f} kg), total
  {merged.mass:.3f} kg. Not a modelling preference: libsolver.so's inverse
  dynamics stops at the last revolute joint's child (link6), so anything hung
  below it contributes nothing to gravity compensation. The TacCap links below are
  therefore visual/collision only and deliberately carry no inertial.

  TCP: eef_link sits at taccap_eef_link (closed fingertip centre), i.e.
  [{eef_in_link6[0]:.4f}, {eef_in_link6[1]:.4f}, {eef_in_link6[2]:.4f}] m in link6,
  which is {math.hypot(eef_in_link6[1], eef_in_link6[2]) * 1000:.1f} mm off the wrist axis.

  Assembly: taccap_flange_link rpy = ({" ".join(f"{v:.6g}" for v in MOUNT_RPY)}). The 90 deg pitch is
  mechanical (TacCap flange is Z-out, link6 is X-out); the yaw is the clocking
  chosen when the gripper is bolted on. Verify the TCP against the real arm
  before recording.
-->
'''
    # Take the stock <robot ...> element opening, renamed.
    opening = re.search(r"<robot\s[^>]*>", body)
    if opening is None:
        raise SystemExit("could not find the <robot> element in X5.urdf")
    body = body[: opening.start()] + '<robot\n  name="X5_taccap_rs00">' + body[opening.end() :]
    # Drop the SolidWorks export comment that now describes someone else's file,
    # and the stock XML declaration (the header above is ours).
    body = re.sub(r"\s*<!-- This URDF was automatically created by SolidWorks.*?-->", "", body, flags=re.S)
    body = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", body)

    return header + body.lstrip("\n") + tail


def print_mass_properties() -> None:
    mount_rot = rpy_to_matrix(MOUNT_RPY)
    flange = np.array(FLANGE_XYZ)
    taccap_mount = taccap_in_mount_frame()
    wrist = wrist_only()
    taccap_flange = taccap_mount.in_frame(rot=mount_rot, offset=flange)
    merged = combine([wrist, taccap_flange], "merged")
    eef_in_link6 = mount_rot @ taccap_eef_in_mount() + flange

    print(f"wrist alone        : {wrist.mass:.4f} kg   COM {np.round(wrist.com, 5)}")
    print(f"TacCap RS00        : {taccap_mount.mass:.4f} kg   COM {np.round(taccap_flange.com, 5)} (in link6)")
    print(f"merged link6       : {merged.mass:.4f} kg   COM {np.round(merged.com, 5)}")
    print("merged inertia (kg m^2):")
    for row in merged.inertia:
        print("   ", " ".join(f"{v:+.6e}" for v in row))
    print(f"eef_link in link6  : {np.round(eef_in_link6, 6)}")
    print(f"  ... {math.hypot(eef_in_link6[1], eef_in_link6[2]) * 1000:.1f} mm off the wrist axis")
    print()
    print("Stock X5 for comparison: 0.700 kg at [0.05435277, 0, 0], eef_link at [0.145, 0, 0].")
    print("The wrist-mass choice moves the gravity torque directly; check it on the arm.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit non-zero if the committed URDF is stale")
    ap.add_argument("--print-mass-properties", action="store_true", help="dump the merge, write nothing")
    args = ap.parse_args()

    if args.print_mass_properties:
        print_mass_properties()
        return 0

    text = build()
    if args.check:
        current = OUT_URDF.read_text() if OUT_URDF.exists() else ""
        if current != text:
            print(f"{OUT_URDF} is stale; run tools/make_taccap_urdf.py", file=sys.stderr)
            return 1
        print(f"{OUT_URDF} is up to date")
        return 0

    OUT_URDF.write_text(text)
    print(f"wrote {OUT_URDF} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
