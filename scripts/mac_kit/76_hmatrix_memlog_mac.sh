#!/usr/bin/env bash
# H-mátrix memória fázisonként (issue #47, 1. lépés; tájékoztató, nincs elfogadási ítélet), 20 kHz, M1 Max 32 GB.
# A H-mátrixos utat BLAB_HMAT_MEMLOG=1 mellett futtatja: a megoldó minden fázisnál (operátor, H(A), H(C),
# közeli LU, Z peremblokk lefoglalása / összerakása / faktorizálása, külső LU, GMRES-adagok) feljegyzi a
# folyamat footprintjét; a feljegyzések a futás JSON-jába kerülnek (coupled_bem_solver_diagnostics.memlog),
# a bemelegítésé (2 × ugyanaz a frekvencia) a warmup_memory.solver_memlog alá; a táblázat: hmat_memlog_report.py.
# A worker naplója ([hmat-mem] sorok) egy félbeszakadt megoldás fázisait is mutatja.
# Kimenet: _beat_kit/results/<dátum>-hmat-memlog/. Kapcsolók: MODELS="h245" (h170: órákig fut, swap),
# F=20000, METAL_TOL (alap 1e-5; MINDEN változat ezt kapja BLAB_HMATRIX_TOL-ként, a cpu is, így a Metal–CPU
# összevetésben azonos a tolerancia; a bejegyzések pontossága eltér: Metal Float32, CPU Float64 kernel),
# VARIANTS="plain gc" (csak plain|gc|f32|cpu, más értékkel a szkript az első futás előtt leáll) (gc: teljes GC minden feljegyzés előtt, csak diagnózis;
# f32: a peremblokk Z Float32-ben, BLAB_HMAT_BORDER_PRECISION=float32; cpu: H(A)/H(C) a CPU-n épül,
# BLAB_HMATRIX_DEVICE=cpu, lassabb). A bemelegítés feljegyzései is
# bekerülnek: <futás>.memlog.txt (BLAB_HMAT_MEMLOG_FILE). WARMUP=0|1|2 (alap 2; 0/1 csak olyan BRANCH-csel, amelynek
# workere ismeri a --warmup-frequencies kapcsolót, különben a szkript az első futás előtt leáll).
# A modellek adatai (kérés, háló, eredmények) csak ezen a gépen maradnak.
source "$(dirname "$0")/_common.sh"
MODELS="${MODELS:-h245}"; F="${F:-20000}"; VARIANTS="${VARIANTS:-plain gc}"
# Közös tolerancia minden változatnak (a megoldó alapértéke eszközönként más: Metal 1e-5, CPU 1e-6).
TOL="${METAL_TOL:-1e-5}"
for V in $VARIANTS; do
  case "$V" in plain|gc|f32|cpu) ;; *) die "ismeretlen változat: '$V' (plain|gc|f32|cpu)";; esac
done
FAILED=0
BRANCH="${BRANCH:-claude/hmat-memlog}"
B="$FORK/BEAT_Engine"
WT="$KIT/wt/hmatmemlog"
git -C "$B" fetch https://github.com/ttakoprivate/BEAT_Engine.git "$BRANCH" || die "branch $BRANCH nem tölthető le"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
# Bemelegítés: WARMUP üresen vagy 2-vel a jelzőt ki sem adjuk (a régebbi workerek, pl. claude/hmat-memlog, nem
# ismerik, és a kapcsolót a parser elutasítja, #53 review); 0 vagy 1 csak olyan branchcsel, amelynek workere ismeri.
WARG=()
case "${WARMUP:-2}" in
  2) ;;
  0|1) grep -q -- '--warmup-frequencies' "$WT/scripts/benchmark_worker.py" \
         || die "WARMUP=$WARMUP: a $BRANCH ($SHA) workere nem ismeri a --warmup-frequencies kapcsolót (BRANCH=claude/hmat-border-blr)"
       WARG=(--warmup-frequencies "$WARMUP") ;;
  *) die "WARMUP=$WARMUP: csak 0, 1 vagy 2" ;;
esac
RES="$KIT/results/$(date +%Y%m%d-%H%M)-hmat-memlog"; mkdir -p "$RES"; cd "$RES"
echo "commit $SHA tol $TOL variants $VARIANTS" | tee meta.txt
[ -d "$KIT/fmm/env" ] || die "hiányzik a H-mátrix csomagkörnyezet: $KIT/fmm/env"
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
export PATH="$(dirname "$JULIA"):$PATH"
PY=("$FORK/venv/bin/python")
export PYTHONPATH="$WT/src"

for M in $MODELS; do
  P=$(ls "$KIT"/reference/20261120-conv_piece_${M}/project/*.blab.json 2>/dev/null | head -1)
  [ -f "$P" ] || { echo "HIBA: nincs projekt ehhez: $M"; FAILED=1; continue; }
  echo "--- kérés $M $(date +%H:%M)"
  "${PY[@]}" "$WT/scripts/capture_boundary_lab_request.py" "$P" --frequencies "$F" --out "$RES/${M}_request.json" \
    || { echo "HIBA: kérés $M"; FAILED=1; continue; }
  for V in $VARIANTS; do
    GCV=0; [ "$V" = gc ] && GCV=1
    BP=float64; [ "$V" = f32 ] && BP=float32
    HDEV=metal; [ "$V" = cpu ] && HDEV=cpu
    OUT="$RES/memlog_${V}_${M}_${F}"
    echo "--- $V $M $F Hz $(date +%H:%M)"
    env BLAB_COUPLED_BEM_SOLVER=hmatrix BLAB_HMATRIX_DEVICE=$HDEV BLAB_HMATRIX_TOL="$TOL" \
      BLAB_HMAT_MEMLOG=1 BLAB_HMAT_MEMLOG_GC=$GCV BLAB_HMAT_BORDER_PRECISION=$BP \
      BLAB_HMAT_MEMLOG_FILE="$OUT.memlog.txt" JULIA_LOAD_PATH="@:$KIT/fmm/env:@stdlib" \
      "${PY[@]}" "$WT/scripts/benchmark_worker.py" --request "$RES/${M}_request.json" --backend cpu \
      --precision float64 --frequencies "$F" --threads "$CORES" --label "hmat-memlog $V $HDEV tol=$TOL $M" \
      ${WARG[@]+"${WARG[@]}"} --out "$OUT.json" >"$OUT.log" 2>&1 || { echo "HIBA $V $M (lásd log)"; FAILED=1; }
    tail -1 "$OUT.log"
    [ -f "$OUT.json" ] && "${PY[@]}" "$WT/scripts/mac_kit/hmat_memlog_report.py" "$OUT.json" --log "$OUT.memlog.txt" \
      | tee "$OUT.txt"
  done
done
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED"
exit "$FAILED"
