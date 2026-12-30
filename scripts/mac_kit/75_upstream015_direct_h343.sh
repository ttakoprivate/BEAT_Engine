#!/usr/bin/env bash
# PR #38 (upstream BEAT 0.15.0) Mac-ellenőrzés közvetlenül a megoldóval, Boundary Lab nélkül
# (a tulajdonos döntése, 28.12.2026). h343, 10 és 20 kHz: Float64 CPU referencia és Float32 Metal
# ugyanazon a commiton, ugyanazzal a már rögzített kéréssel; elfogadás: u015_check.py
# (≤ 0,1 dB a csúcs alatti 20 dB-en belül, ≤ 1 dB mélyebben, komplex hiba ≤ 1e-2).
# Futtatás: másold _beat_kit/-be (u015_check.py-vel együtt), queue/75_upstream015_direct_h343.sh.job.
# Kérés: REQ=... (alapértelmezés: a 27.12-i 6. lépés h343_request.json-ja; 2 kHz nincs benne).
source "$(dirname "$0")/_common.sh"
FREQS="${FREQS:-10000 20000}"
BRANCH=claude/upstream-beat-0.15.0; URL=https://github.com/ttakoprivate/BEAT_Engine.git
B="$FORK/BEAT_Engine"; WT="$KIT/wt/u015"
REQ="${REQ:-$(ls -d "$KIT"/results/*-step6-h343/h343_request.json 2>/dev/null | tail -1)}"
[ -f "$REQ" ] || die "nincs rögzített h343 kérés (REQ=...)"
git -C "$B" fetch "$URL" "$BRANCH" || die "fetch"
rm -rf "$WT"; git -C "$B" worktree prune; git -C "$B" worktree add --detach "$WT" FETCH_HEAD || die "worktree"
SHA=$(git -C "$WT" rev-parse --short HEAD)
RES="$KIT/results/$(date +%Y%m%d-%H%M)-u015-h343"; mkdir -p "$RES"; cd "$RES"
exec > >(tee -a "$RES/job.log") 2>&1
caffeinate -i -w $$ &
echo "commit $SHA, request $REQ" | tee meta.txt
export PATH="$(dirname "$JULIA"):$PATH" PYTHONPATH="$WT/src"
PY="$FORK/venv/bin/python"
"$PY" -c "import beat_engine; print('beat_engine', beat_engine.__version__, beat_engine.__file__)"
for BK in cpu metal; do "$PY" -m beat_engine instantiate --backend $BK --julia "$JULIA" > "instantiate_$BK.log" 2>&1 \
  || { echo "HIBA instantiate $BK"; tail -5 "instantiate_$BK.log"; }; done
CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
FAILED=0; VERDICT=0
for F in $FREQS; do
  for R in "ref64 cpu float64" "f32 metal float32"; do set -- $R
    echo "--- $1 $F Hz $(date +%H:%M)"
    "$PY" "$WT/scripts/benchmark_worker.py" --request "$REQ" --backend $2 --precision $3 --frequencies $F \
      --threads "$CORES" --label "u015 $1" --out "$RES/${1}_$F.json" > "$RES/${1}_$F.log" 2>&1 \
      || { echo "HIBA $1 $F"; tail -3 "$RES/${1}_$F.log"; FAILED=1; }
  done
  # The checker's own exit status decides (no pipe: with `| tee` the status would be tee's unless
  # pipefail is set, so a FAIL could end the kit with verdict 0; PR #38 review).
  echo "=== $F Hz"
  python3 "$WT/scripts/mac_kit/u015_check.py" "$RES/ref64_$F.json" "$RES/f32_$F.json" --request "$REQ" \
    --roles cpu:float64,metal:float32 --frequency "$F" --complex-bound 0.01 > "$RES/check_$F.txt" 2>&1 && CHECK=0 || CHECK=$?
  cat "$RES/check_$F.txt"
  [ $CHECK -eq 0 ] || { echo "ÍTÉLET $F Hz: FAIL (u015_check exit $CHECK)"; VERDICT=1; }
done
git -C "$B" worktree remove --force "$WT"
echo "DONE $(date +%H:%M) futáshiba=$FAILED ítélet=$VERDICT" | tee DONE.txt
[ $FAILED -ne 0 ] && exit 1; exit $VERDICT
