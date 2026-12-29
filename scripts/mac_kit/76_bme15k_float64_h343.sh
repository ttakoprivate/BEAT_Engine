#!/usr/bin/env bash
# #39 (beat-metal-experimental, "BME"): a 15 kHz-es kiugró pont tisztázása Float64 referenciával a h343
# modellen (27.12.: BME vs. stock 4,10 dB a V-poláris mély tartományában, f64 referencia nélkül).
# Csak mérés, megoldást és alapvonalat nem változtat. Futtatás: másold _beat_kit/-be (bme15k_check.py-vel
# együtt), és tedd a sorba (queue/76_bme15k_float64_h343.sh.job). Kimenet: _beat_kit/results/<dátum>-bme15k-h343/.
#  1) a h343 kérés rögzítése 15 kHz-re (scripts/capture_boundary_lab_request.py, memory-fork venv),
#  2) ref64: sűrű út, CPU, Float64 (benchmark_worker.py) -- ez a hiányzó referencia,
#  3) mf32: memory-fork Metal Float32 ugyanazzal a kéréssel (kontroll, ugyanaz a szabály),
#  4) bme15k_check.py: dB-szabály (<= 0,1 dB a csúcs alatti 20 dB-en belül, <= 1 dB mélyebben) és komplex
#     korlát 1e-2 gerjesztésenként; a legrosszabb pont indexe, szintje és a két komplex érték.
# A 27.12-i BME és stock futások nem ezzel a harness-szel készültek (Boundary Lab 0.5.1, saját mérőszkript),
# ezért a nyers eredményeiket a kit nem tudja automatikusan beolvasni. Ha semleges JSON-ba vannak alakítva
# (formátum: bme15k_check.py fejléce), add meg őket: CAND_BME=... CAND_STOCK=... ./76_bme15k_float64_h343.sh;
# ekkor a kimenet a két jelölt eltérésének helyén mindkettő hibáját is mutatja a Float64-hez képest.
# Más frekvencia: FREQ=2000 (a kérést mindig frissen rögzíti, így 2 kHz-hez sem kell külön kérés).
# A kontrollfutásnak minden sorban ténylegesen metal:float32-ként kell lefutnia (pl. BLAB_FORCE_FLOAT64 melletti
# CPU-visszaesés bemeneti hiba). Bemelegítés csak a mért frekvencián (--warmup-frequencies), mert a kérés
# gerjesztési súlysorai frekvenciánként vannak.
# Kilépési kód: 0 minden jelölt megfelel, 2 nincs hibás, de van NYITOTT (hiba egzakt nulla referenciaponton,
# abszolút korlát nincs), 3 van nem megfelelő jelölt, 1 futás- vagy bemeneti hiba.
source "$(dirname "$0")/_common.sh"
FREQ="${FREQ:-15000}"
BRANCH=claude/bme-15khz-float64-kit
B="$FORK/BEAT_Engine"; WT="$KIT/wt/bme15k"
git -C "$B" fetch origin "$BRANCH" || die "branch $BRANCH nem tölthető le"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
RES="$KIT/results/$(date +%Y%m%d-%H%M)-bme15k-h343"; mkdir -p "$RES"; cd "$RES"
exec > >(tee -a "$RES/job.log") 2>&1
caffeinate -i -w $$ &
P="$KIT/reference/20261120-conv_piece_h343/project/HF_piece_h343.blab.json"
[ -f "$P" ] || P=$(ls "$KIT"/reference/20261120-conv_piece_h343/project/*.blab.json | head -1)
echo "commit $SHA, $FREQ Hz" | tee meta.txt
export PATH="$(dirname "$JULIA"):$PATH" PYTHONPATH="$WT/src"   # benchmark_worker.py indítja a `julia`-t
PY="$FORK/venv/bin/python"
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
FAILED=0

echo "--- 1) kérés rögzítése $(date +%H:%M)"
"$PY" "$WT/scripts/capture_boundary_lab_request.py" "$P" --frequencies "$FREQ" \
  --out "$RES/h343_request_$FREQ.json" || die "kérés rögzítése sikertelen"
for BK in cpu metal; do "$PY" -m beat_engine instantiate --backend $BK --julia "$JULIA" > "instantiate_$BK.log" 2>&1 \
  || { echo "HIBA instantiate $BK"; tail -5 "instantiate_$BK.log"; FAILED=1; }; done

for R in "ref64 cpu float64" "mf32 metal float32"; do set -- $R
  echo "--- $1 $FREQ Hz $(date +%H:%M)"
  "$PY" "$WT/scripts/benchmark_worker.py" --request "$RES/h343_request_$FREQ.json" --backend $2 --precision $3 \
    --frequencies "$FREQ" --warmup-frequencies "$FREQ" --threads "$CORES" --label "bme15k $1" --out "$RES/${1}_$FREQ.json" > "$RES/${1}_$FREQ.log" 2>&1 \
    || { echo "HIBA $1 $FREQ"; tail -3 "$RES/${1}_$FREQ.log"; FAILED=1; }
done

echo "--- 4) összevetés $(date +%H:%M)"
CANDS=("memory-fork-f32=$RES/mf32_$FREQ.json")
[ -n "$CAND_BME" ] && CANDS+=("bme=$CAND_BME")
[ -n "$CAND_STOCK" ] && CANDS+=("stock=$CAND_STOCK")
VERDICT=0
python3 "$WT/scripts/mac_kit/bme15k_check.py" "$RES/ref64_$FREQ.json" "${CANDS[@]}" --role memory-fork-f32=metal:float32 --frequency "$FREQ" \
  > "$RES/check_$FREQ.txt" || VERDICT=$?
cat "$RES/check_$FREQ.txt"
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED ítélet=$VERDICT" | tee DONE.txt
[ $FAILED -ne 0 ] && exit 1; exit $VERDICT
