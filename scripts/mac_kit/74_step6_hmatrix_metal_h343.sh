#!/usr/bin/env bash
# Roadmap 6. lépés, Metal-változat: mint a 73-as, de a H-mátrix építésének elemeit a GPU számolja
# (BLAB_HMATRIX_DEVICE=metal: Float32 elem-kernel, pontos Float64 közeltér, ComplexF64 blokkok és megoldás,
# alap ACA-tűrés 1e-5), a GMRES a gerjesztéseket kötegben oldja, a sugárzás-visszajátszás H(C)-t és egyszer
# faktorizált közeltér-LU-t használ (branch claude/step6-hmatrix-metal). A H-mátrixos futás továbbra is a
# cpu backenden fut (a csatolt rendszer Float64), csak az építés elemei mennek a GPU-ra.
# Az összegzés után tájékoztatásul az új kód CPU-s H-mátrixos futása is lefut (hmatcpu_*, nem része az ítéletnek).
# METAL_TOL=1e-5: az ACA-tűrés a Metal-futásban (alapérték 1e-5); SKIP_HMATCPU=1: a tájékoztató CPU-futás kimarad.
# Eredeti 73-as leírás:
# Roadmap 6. lépés: H-mátrixos BEM-út (BLAB_COUPLED_BEM_SOLVER=hmatrix) a h343 modellen, 10 és 20 kHz.
# Csak mérés, megoldást és alapvonalat nem változtat. Futtatás: másold _beat_kit/-be, és tedd a sorba
# (queue/73_step6_hmatrix_h343.sh.job). Kimenet: _beat_kit/results/<dátum>-step6-h343/.
# Frekvenciánként három külön worker-folyamat (scripts/benchmark_worker.py, egy sweep):
#   ref64   sűrű út, CPU, Float64 (referencia)
#   hmat    H-mátrixos út, CPU, Float64 (FMM3D, Krylov, LinearMaps, KernelAbstractions, Adapt: $KIT/fmm/env)
#   dense32 sűrű éles út, Metal, Float32 (csak a memória-összehasonlításhoz)
# Elfogadás (docs/ROADMAP.md, összegzés: step6_summary.py): kimenetenként és gerjesztésenként <= 0,1 dB
# 20 dB-en belül, <= 1 dB a mélyebb nullhelyeken, a legnagyobb komplex relatív hiba kiírva (a korlátot a
# tulajdonos adja meg: COMPLEX_BOUND=...; nélküle az eredmény "UNDECIDED"), csúcsmemória <= 35 % a kisebbik
# sűrű csúcshoz képest. Időadat csak tájékoztató egyszeri mérés, teljesítményállítás nincs.
# Kilépési kód: 0 elfogadva, 1 hiba vagy részleges futás, 2 eldöntetlen (pl. nincs komplex korlát).
# Részleges futás: FREQS="10000" ./73_step6_hmatrix_h343.sh (korlátozottként jelölve, kód 1).
# Tűrések: COMPLEX_BOUND=0.01 ZERO_ABS="exterior_pressure=1e-6" ./73_step6_hmatrix_h343.sh
source "$(dirname "$0")/_common.sh"
FREQS="${FREQS:-10000 20000}"
FAILED=0
BRANCH=claude/step6-hmatrix-metal
B="$FORK/BEAT_Engine"
WT="$KIT/wt/step6metal"
git -C "$B" fetch origin "$BRANCH" || die "branch $BRANCH nem tölthető le"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
RES="$KIT/results/$(date +%Y%m%d-%H%M)-step6-metal-h343"; mkdir -p "$RES"; cd "$RES"
echo "commit $SHA" | tee meta.txt
P="$KIT/reference/20261120-conv_piece_h343/project/HF_piece_h343.blab.json"
[ -f "$P" ] || P=$(ls "$KIT"/reference/20261120-conv_piece_h343/project/*.blab.json | head -1)
[ -d "$KIT/fmm/env" ] || die "hiányzik a H-mátrix csomagkörnyezet: $KIT/fmm/env"
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
export PATH="$(dirname "$JULIA"):$PATH"   # benchmark_worker.py indítja a `julia`-t
PY=("$FORK/venv/bin/python")
export PYTHONPATH="$WT/src"

echo "--- 1) kérés rögzítése $(date +%H:%M)"
"${PY[@]}" "$WT/scripts/capture_boundary_lab_request.py" "$P" --frequencies 10000 20000 \
  --out "$RES/h343_request.json" || die "kérés rögzítése sikertelen"

# name backend precision extra-env...
run() {
  local NAME=$1 BACKEND=$2 PREC=$3 F=$4; shift 4
  echo "--- $NAME $F Hz $(date +%H:%M)"
  env "$@" "${PY[@]}" "$WT/scripts/benchmark_worker.py" --request "$RES/h343_request.json" --backend "$BACKEND" \
    --precision "$PREC" --frequencies "$F" --threads "$CORES" --label "step6 $NAME" \
    --out "$RES/${NAME}_${F}.json" >"$RES/${NAME}_${F}.log" 2>&1 || { echo "HIBA $NAME $F (lásd log)"; FAILED=1; }
  tail -1 "$RES/${NAME}_${F}.log"
}

for F in $FREQS; do
  run ref64 cpu float64 "$F" BLAB_COUPLED_BEM_SOLVER=dense
  run hmat cpu float64 "$F" BLAB_COUPLED_BEM_SOLVER=hmatrix BLAB_HMATRIX_DEVICE=metal ${METAL_TOL:+BLAB_HMATRIX_TOL=$METAL_TOL} \
    JULIA_LOAD_PATH="@:$KIT/fmm/env:@stdlib"
  run dense32 metal float32 "$F" BLAB_COUPLED_BEM_SOLVER=dense
done

echo "--- összegzés $(date +%H:%M)"
SUMMARY=0
BOUND=(); [ -n "${COMPLEX_BOUND:-}" ] && BOUND=(--complex-bound "$COMPLEX_BOUND")
# ZERO_ABS="mennyiség=Pa mennyiség=érték ..." – abszolút tűrés a pontosan nulla referenciapontokra (tulajdonos adja meg)
for Z in ${ZERO_ABS:-}; do BOUND+=(--zero-abs-tolerance "$Z"); done
python3 "$WT/scripts/mac_kit/step6_summary.py" "$RES" --request "$RES/h343_request.json" --commit "$SHA" \
  --frequencies "$(echo $FREQS | tr ' ' ',')" "${BOUND[@]}" --json "$RES/summary.json" > summary.txt || SUMMARY=$?
cat summary.txt
# Tájékoztató: ugyanez a kód CPU-s építéssel (tol 1e-6, mint a 73-as futásban), az ítéletbe nem számít.
FAILED_MAIN=$FAILED
[ "${SKIP_HMATCPU:-0}" = 1 ] || for F in $FREQS; do
  run hmatcpu cpu float64 "$F" BLAB_COUPLED_BEM_SOLVER=hmatrix BLAB_HMATRIX_DEVICE=cpu JULIA_LOAD_PATH="@:$KIT/fmm/env:@stdlib"
done
# H-mátrix-diagnosztika (építési idők, tárolás, GMRES-iterációk) frekvenciánként
FAILED=$FAILED_MAIN   # a tájékoztató CPU-futás hibája nem írja felül az ítélet kilépési kódját
"${PY[@]}" "$WT/scripts/mac_kit/step6_hmat_diag.py" "$RES"/hmat_*.json "$RES"/hmatcpu_*.json | tee "$RES/hmat_diag.txt" || true
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED összegzés=$SUMMARY"
# Futáshiba esetén 1, különben az összegzés kódja (0 elfogadva, 1 nem elfogadva, 2 eldöntetlen).
[ "$FAILED" -ne 0 ] && exit 1
exit "$SUMMARY"
