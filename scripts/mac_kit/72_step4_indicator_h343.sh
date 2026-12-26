#!/usr/bin/env bash
# Roadmap 4. lépés: Float32 összeállítási hiba indikátora (#10, #14) a h343 modellen, 10 és 20 kHz.
# Csak mérés, megoldást és alapvonalat nem változtat. Futtatás: másold _beat_kit/-be, és tedd a sorba
# (queue/72_step4_indicator_h343.sh.job). Kimenet: _beat_kit/results/<dátum>-step4-h343/.
#  1) a h343 kérés rögzítése (scripts/capture_boundary_lab_request.py, 10 és 20 kHz),
#  2) pontosság: indikátor vs. valódi összeállítási hiba (teljes Float64 sűrű referencia), 4 mag/seed,
#     elfogadás: 1/3 <= |becslés| / |valódi| <= 3 minden gerjesztésre és meghajtóra,
#  3) költség: 3 váltakozó futás indikátorral és nélküle, frekvenciánként külön folyamat (docs/Benchmarking.md),
#     elfogadás: medián többletidő <= 20 % egy frekvenciapontra, a szórástartományon kívül.
# Kilépési kód: 0 csak akkor, ha minden futás sikeres és mindkét kritérium teljes adaton teljesül.
# Részleges futás: FREQS="10000" ./72_step4_indicator_h343.sh (az összegzés ezt korlátozottként jelöli, kód 1).
source "$(dirname "$0")/_common.sh"
FREQS="${FREQS:-10000 20000}"
FAILED=0
BRANCH=claude/step4-indicator-h343
B="$FORK/BEAT_Engine"
WT="$KIT/wt/step4"
git -C "$B" fetch origin "$BRANCH" || die "branch $BRANCH nem tölthető le"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
ENGINE="$WT/src/beat_engine/julia_local"
SCRIPT="$ENGINE/scripts/step4_indicator_request.jl"
RES="$KIT/results/$(date +%Y%m%d-%H%M)-step4-h343"; mkdir -p "$RES"; cd "$RES"
echo "commit $SHA" | tee meta.txt
P="$KIT/reference/20261120-conv_piece_h343/project/HF_piece_h343.blab.json"
[ -f "$P" ] || P=$(ls "$KIT"/reference/20261120-conv_piece_h343/project/*.blab.json | head -1)
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)

echo "--- 1) kérés rögzítése $(date +%H:%M)"
PYTHONPATH="$WT/src" "$FORK/venv/bin/python" "$WT/scripts/capture_boundary_lab_request.py" "$P" \
  --frequencies 10000 20000 --out "$RES/h343_request.json" || die "kérés rögzítése sikertelen"

# Az indikátor prototípus feltételei: CPU split LU memóriában, fluxus-elimináció, UMFPACK FEM.
export BLAB_COUPLED_DENSE_REFINEMENT=1 BLAB_COUPLED_DENSE_SPLIT=1 BLAB_COUPLED_DENSE_SPILL=0 \
  BLAB_COUPLED_FEM_FLOAT64=1 BLAB_COUPLED_DENSE_SOLVER=lu BLAB_COUPLED_INTERFACE_FLUX_ELIMINATION=1 \
  BLAB_COUPLED_TRANSDUCER_CONDENSATION=1 BLAB_COUPLED_FEM_SOLVER=umfpack BLAB_COUPLED_DENSE_FLOAT64=0 \
  BLAB_COUPLED_INTERFACE_RADIATION=off
JL=("$JULIA" --project="$ENGINE" --heap-size-hint=48G)

echo "--- 2) pontosság $(date +%H:%M)"
for F in $FREQS; do
  "${JL[@]}" -t "$CORES" "$SCRIPT" "$RES/h343_request.json" accuracy --frequencies $F --backend cpu \
    --seeds 101,102,103,104 --out "$RES/accuracy.jsonl" >"$RES/accuracy_$F.log" 2>&1 || { echo "HIBA accuracy $F (lásd log)"; FAILED=1; }
done

echo "--- 3) költség $(date +%H:%M)"
# Folyamatonként két sweep: 1 = első (fordítással), 2 = meleg ismétlés ugyanabban a folyamatban.
for F in $FREQS; do
  for R in 1 2 3; do
    if [ $((R % 2)) -eq 1 ]; then ORDER="off on"; else ORDER="on off"; fi
    for I in $ORDER; do
      OPENBLAS_NUM_THREADS=$CORES "${JL[@]}" -t "$CORES" "$SCRIPT" "$RES/h343_request.json" timing \
        --frequencies $F --backend cpu --indicator $I --repeat $R --out "$RES/timing_$F.jsonl" >/dev/null 2>"$RES/timing_${F}_${R}_$I.log" \
        || { echo "HIBA timing $F $R $I (lásd log)"; FAILED=1; }
    done
  done
done

echo "--- összegzés $(date +%H:%M)"
SUMMARY=0
python3 "$WT/scripts/mac_kit/step4_summary.py" "$RES" --frequencies "$(echo $FREQS | tr ' ' ',')" > summary.txt || SUMMARY=$?
cat summary.txt
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED összegzés=$SUMMARY"
[ "$FAILED" -eq 0 ] && [ "$SUMMARY" -eq 0 ]
