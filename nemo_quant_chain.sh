#!/bin/bash
# Wait for the NemoChonk measurement to finish, then quantize + compile (6.0U).
cd /home/westfox35/exl2work/exllamav2-Fork
PY=/home/westfox35/exl2work/venv/bin/python
WORK=/home/westfox35/exl2work/nemo_work6
OUT=/home/westfox35/exl2work/models/NemoChonk-Nano-95B-A7B-EXL25-6U-HAD-AWQ-HB16
LOG=/home/westfox35/exl2work/nemo_quant.log

echo "[chain] waiting for measurement to finish (measurement.json)..." >> "$LOG"
while true; do
    if [ -f "$WORK/measurement.json" ]; then
        echo "[chain] measurement finished (measurement.json present)" >> "$LOG"
        break
    fi
    if ! pgrep -f "convert.py.*nemo_work6" > /dev/null; then
        sleep 5
        if [ -f "$WORK/measurement.json" ]; then
            echo "[chain] measurement finished" >> "$LOG"
            break
        fi
        echo "[chain] measurement process exited without measurement.json; aborting quant" >> "$LOG"
        exit 1
    fi
    sleep 30
done

echo "[chain] starting quantize + compile" >> "$LOG"
QWORK=/home/westfox35/exl2work/nemo_quant6
$PY convert.py -i /home/westfox35/exl2work/models/NemoChonk-Nano-95B-A7B-BF16 \
    -o "$QWORK" -m "$WORK/measurement.json" -cf "$OUT" \
    -b 6.0 -x25u 6 -x25g 64 -hb 16 -x25h -x25a -d 0,1,2,3 \
    -r 16 -l 2048 -nr >> "$LOG" 2>&1
echo "[chain] quant exit code $?" >> "$LOG"
