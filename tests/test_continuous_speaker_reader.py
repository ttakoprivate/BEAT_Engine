"""Regression tests for scripts/continuous_speaker_reader.py (PR #19 review of 2026-11-29)."""

import base64
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

# Optional outside the dev extra: skip instead of failing collection.
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

_SPEC = importlib.util.spec_from_file_location(
    "continuous_speaker_reader", Path(__file__).resolve().parents[1] / "scripts" / "continuous_speaker_reader.py"
)
reader = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reader)

NG, NI, NPTS = 2, 3, 3
N = NG + NI
DRIVER = {
    "cms_m_per_n": 1e-3,
    "lumped_sealed_rear_chamber": None,
    "rms_n_s_per_m": 1.5,
    "mmd_kg": 0.01,
    "semi_inductance": None,
    "re_ohm": 6.0,
    "le_h": 1e-4,
    "bl_n_per_a": 5.0,
}
RHO, C = 1.2, 343.0


def _model_matrices(seed=7):
    rng = np.random.default_rng(seed)
    sym = rng.standard_normal((N, N))
    k = sym @ sym.T + N * np.eye(N)
    m = np.diag(rng.uniform(0.5, 1.5, N)) * 1e-4
    loss = np.diag(rng.uniform(0.0, 0.1, N)) * 1e-5
    return {
        "K": k,
        "M": m,
        "loss": loss,
        "gram": np.diag([2.0, 3.0]),
        "trace": rng.standard_normal((NG, NPTS)),
        "flux": rng.standard_normal((NPTS, NG)),
        "surface": rng.standard_normal((N, 1)) * 1e-2,
        "force": rng.standard_normal((N, 1)) * 1e-2,
        "bem_velocity": rng.standard_normal((NPTS, 1)),
        "bem_force": rng.standard_normal((NPTS, 1)) * 1e-3,
        "drive": np.ones((1, 1)),
    }, rng.standard_normal((N, N)) * 1e-2


def _encode(matrix, storage):
    if storage == "coo":
        rows, cols = np.nonzero(matrix)
        return {
            "storage": "coo",
            "shape": list(matrix.shape),
            "rows": rows.tolist(),
            "columns": cols.tolist(),
            "values": matrix[rows, cols].tolist(),
        }
    data = np.asarray(matrix, dtype="<f8").tobytes(order="F")
    return {"storage": "f64le-column-major", "shape": list(matrix.shape), "base64": base64.b64encode(data).decode()}


def _model_json(storage, with_wall):
    mats, wall = _model_matrices()
    sparse_keys = {"K", "M", "loss"} if storage == "coo" else set()
    walls = []
    if with_wall:
        walls.append(
            {
                "thickness_m": 0.02,
                "flow_resistivity_pa_s_per_m2": 10000.0,
                "matrix": _encode(wall * (wall > 0), storage),
            }
        )
    return {
        "metadata": {"format": "continuous-speaker-v1", "phasor": "exp(+i omega t)"},
        "ports": ["p1"],
        "drivers": [DRIVER],
        "band": [100.0, 2000.0],
        "c": C,
        "rho": RHO,
        "geometry": {"points": np.eye(NPTS).tolist(), "triangles": [[0, 1, 2]]},
        "matrices": {k: _encode(v, "coo" if k in sparse_keys else "f64le-column-major") for k, v in mats.items()},
        "walls": walls,
    }


def _write_archive(path, model, fixed_npz=None, tamper=None, frequencies=(500.0,)):
    files = {"model.json": json.dumps(model).encode()}
    manifest = {
        "files": {"experimental_continuous_interior": {"path": "model.json"}},
        "excitation_port_ids": model["ports"],
        "frequencies_hz": list(frequencies),
    }
    if fixed_npz is not None:
        manifest["files"]["fixed_sources"] = {"path": "fixed.npz"}
        files["fixed.npz"] = fixed_npz
    files["manifest.json"] = json.dumps(manifest).encode()
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if tamper is not None:
        files.update(tamper)  # replace bytes after hashing: the stored checksum is now wrong
    files["checksums.json"] = json.dumps(checksums).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def _reference(f, p, u, with_wall):
    """Independent monolithic dense ComplexF64 solve of interior, mechanical and electrical equations."""
    mats, wall = _model_matrices()
    s = 2j * np.pi * f
    k = 2 * np.pi * f / C
    scale = -RHO * s
    a = mats["K"] - k**2 * (mats["M"] - 1j * mats["loss"])
    if with_wall:
        ratio = f / 10000.0
        impedance = RHO * C * (1 + (0.070 - 0.107j) * ratio**-0.632)
        porous_k = k * (1 + (0.109 - 0.160j) * ratio**-0.618)
        a = a - scale * (1j * np.tan(porous_k * 0.02) / impedance) * (wall * (wall > 0))
    d = DRIVER
    zm = d["rms_n_s_per_m"] + s * d["mmd_kg"] + 1 / (d["cms_m_per_n"] * s)
    ze = d["re_ohm"] + s * d["le_h"]
    bl = d["bl_n_per_a"]
    gamma = mats["trace"] @ p
    surf, force = mats["surface"], mats["force"]
    lhs = np.zeros((NI + 2, NI + 2), dtype=complex)
    lhs[:NI, :NI] = a[NG:, NG:]
    lhs[:NI, NI] = -scale * surf[NG:, 0]
    lhs[NI, :NI] = -force[NG:, 0]
    lhs[NI, NI], lhs[NI, NI + 1] = zm, -bl
    lhs[NI + 1, NI], lhs[NI + 1, NI + 1] = bl, ze
    rhs = np.vstack((-a[NG:, :NG] @ gamma, force[:NG].T @ gamma - mats["bem_force"].T @ p, mats["drive"] @ u)).astype(
        complex
    )
    x = np.linalg.solve(lhs, rhs)
    interior, v, current = x[:NI], x[NI : NI + 1], x[NI + 1 :]
    residual = a[:NG, :NG] @ gamma + a[:NG, NG:] @ interior - scale * surf[:NG] @ v
    q = mats["flux"] @ np.linalg.solve(mats["gram"], residual) + scale * mats["bem_velocity"] @ v
    return q, v, current


def _loads():
    rng = np.random.default_rng(3)
    p = rng.standard_normal((NPTS, 2)) + 1j * rng.standard_normal((NPTS, 2))
    p[:, 1] = 0.0  # second excitation: voltage only
    u = np.array([[0.0, 2.83]])
    return p, u


def _max_rel(candidate, reference):
    assert np.all(reference != 0)
    return float(np.max(np.abs((candidate - reference) / reference)))


@pytest.mark.parametrize("with_wall", [False, True])
@pytest.mark.parametrize("storage", ["f64le-column-major", "coo"])
def test_dense_and_coo_encodings_match_independent_reference(tmp_path, storage, with_wall):
    speaker = reader.ContinuousSpeaker(_write_archive(tmp_path / "m.blabsp", _model_json(storage, with_wall)))
    p, u = _loads()
    for f in (200.0, 500.0, 1500.0):
        got = speaker.evaluate(f, p, u)
        ref = _reference(f, p, u, with_wall)
        for name, g, r in zip(("q", "velocity", "current"), got, ref):
            assert g.shape == r.shape, name
            for j in range(r.shape[1]):  # pointwise complex relative error per output and excitation
                assert _max_rel(g[:, j], r[:, j]) < 1e-10, (name, j, f)


def _traces_npz(speaker, frequencies, factor=1.0):
    p = np.random.default_rng(11).standard_normal((len(frequencies), 1, NPTS)) + 0j
    q = np.stack([speaker.evaluate(f, p[i].T, 2.83 * np.eye(1))[0].T for i, f in enumerate(frequencies)])
    buffer = io.BytesIO()
    np.savez(
        buffer,
        pressure_pa=p,
        normal_derivative_pa_per_m=q * factor,
        triangles=speaker.triangles,
        points_m=speaker.points_m,
    )
    return buffer.getvalue()


def test_sampled_trace_replay_verifies_npz_checksum(tmp_path):
    model = _model_json("coo", True)
    speaker = reader.ContinuousSpeaker(_write_archive(tmp_path / "base.blabsp", model))
    frequencies = (300.0, 900.0)
    good = _traces_npz(speaker, frequencies)
    ok = _write_archive(tmp_path / "ok.blabsp", model, good, frequencies=frequencies)
    rows = reader.check_sampled_traces(ok, 2.83)
    assert [r["frequency_hz"] for r in rows] == list(frequencies)
    assert max(r["relative_flux_error"] for r in rows) < 1e-12

    # Readable NPZ with a doubled q trace, stored under the original (now wrong) SHA-256.
    doubled = _traces_npz(speaker, frequencies, factor=2.0)
    with np.load(io.BytesIO(doubled)) as check:
        assert check["normal_derivative_pa_per_m"].shape == (2, 1, NPTS)
    bad = _write_archive(tmp_path / "bad.blabsp", model, good, tamper={"fixed.npz": doubled}, frequencies=frequencies)
    with pytest.raises(ValueError, match="Checksum mismatch for fixed.npz"):
        reader.check_sampled_traces(bad, 2.83)


def test_missing_checksum_entry_is_rejected(tmp_path):
    path = _write_archive(tmp_path / "m.blabsp", _model_json("f64le-column-major", False))
    with zipfile.ZipFile(path) as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
    checksums = json.loads(members["checksums.json"])
    del checksums["model.json"]
    members["checksums.json"] = json.dumps(checksums).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="Checksum mismatch for model.json"):
        reader.ContinuousSpeaker(path)
