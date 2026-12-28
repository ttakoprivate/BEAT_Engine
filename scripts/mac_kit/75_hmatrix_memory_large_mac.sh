#!/usr/bin/env bash
# H-mátrix memóriapróba nagyobb hálókon (tájékoztató, nincs elfogadási ítélet), 20 kHz, M1 Max 32 GB.
#   h245 (rend ~39k): H-mátrix (Metal-építés, cpu backend, Float64 rendszer) és sűrű Float32 Metal; a kettőt
#        egymáshoz méri (hmat_pair_compare.py) – egyik sem pontos referencia, a sűrű Float64 nem fér el a gépen.
#   h170 (rend ~78k): csak H-mátrix; sűrűn ezen a gépen nem fut (A100/H200-on ~84 GB GPU-memória kellett).
# Kimenet: _beat_kit/results/<dátum>-hmat-large/. Kapcsolók: MODELS="h245 h170", F=20000, METAL_TOL (alap 1e-5),
# SKIP_DENSE=1 (a sűrű h245-futás kimarad). A sűrű futás a gép memóriáját kimerítheti (swap): utolsóként fut.
source "$(dirname "$0")/_common.sh"
MODELS="${MODELS:-h245 h170}"; F="${F:-20000}"
FAILED=0
BRANCH=claude/step6-hmatrix-metal
B="$FORK/BEAT_Engine"
WT="$KIT/wt/hmatlarge"
git -C "$B" fetch origin "$BRANCH" || die "branch $BRANCH nem tölthető le"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
RES="$KIT/results/$(date +%Y%m%d-%H%M)-hmat-large"; mkdir -p "$RES"; cd "$RES"
echo "commit $SHA" | tee meta.txt
[ -d "$KIT/fmm/env" ] || die "hiányzik a H-mátrix csomagkörnyezet: $KIT/fmm/env"
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
export PATH="$(dirname "$JULIA"):$PATH"
PY=("$FORK/venv/bin/python")
export PYTHONPATH="$WT/src"

# name model backend precision extra-env...
run() {
  local NAME=$1 M=$2 BACKEND=$3 PREC=$4; shift 4
  echo "--- $NAME $M $F Hz $(date +%H:%M)"
  env "$@" "${PY[@]}" "$WT/scripts/benchmark_worker.py" --request "$RES/${M}_request.json" --backend "$BACKEND" \
    --precision "$PREC" --frequencies "$F" --threads "$CORES" --label "hmat-large $NAME $M" \
    --out "$RES/${NAME}_${M}_${F}.json" >"$RES/${NAME}_${M}_${F}.log" 2>&1 || { echo "HIBA $NAME $M (lásd log)"; FAILED=1; }
  tail -1 "$RES/${NAME}_${M}_${F}.log"
}

for M in $MODELS; do
  P=$(ls "$KIT"/reference/20261120-conv_piece_${M}/project/*.blab.json 2>/dev/null | head -1)
  [ -f "$P" ] || { echo "HIBA: nincs projekt ehhez: $M"; FAILED=1; continue; }
  echo "--- kérés $M $(date +%H:%M)"
  "${PY[@]}" "$WT/scripts/capture_boundary_lab_request.py" "$P" --frequencies "$F" --out "$RES/${M}_request.json" \
    || { echo "HIBA: kérés $M"; FAILED=1; continue; }
  run hmat "$M" cpu float64 BLAB_COUPLED_BEM_SOLVER=hmatrix BLAB_HMATRIX_DEVICE=metal \
    ${METAL_TOL:+BLAB_HMATRIX_TOL=$METAL_TOL} JULIA_LOAD_PATH="@:$KIT/fmm/env:@stdlib"
  "${PY[@]}" "$WT/scripts/mac_kit/step6_hmat_diag.py" "$RES/hmat_${M}_${F}.json" | tee -a "$RES/hmat_diag.txt" || true
done
# sűrű Float32 csak a h245-ön, utolsóként
if [ "${SKIP_DENSE:-0}" != 1 ] && [[ " $MODELS " == *" h245 "* ]] && [ -f "$RES/h245_request.json" ]; then
  run dense32 h245 metal float32 BLAB_COUPLED_BEM_SOLVER=dense
  if [ -f "$RES/hmat_h245_${F}.json" ] && [ -f "$RES/dense32_h245_${F}.json" ]; then
    echo "--- h245: H-mátrix a sűrű Float32-höz mérve"
    "${PY[@]}" "$WT/scripts/mac_kit/hmat_pair_compare.py" "$RES/hmat_h245_${F}.json" "$RES/dense32_h245_${F}.json" \
      | tee "$RES/compare_h245.txt"
  fi
fi
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED"
exit "$FAILED"
