# Run inside an empty copy of the code and its cards. Re-read all source assets.
set -eu
source env.sh
"$P" -m venv --system-site-packages --without-pip .venv
export P="$PWD/.venv/bin/python"
set -x
"$P" sources.py
bash parent.sh
bash legacy_test.sh
"$P" panels.py
"$P" diagnose.py
"$P" -u training.py --smoke
"$P" preflight.py
"$P" -u training.py
bash validation.sh
sha256sum grid.py reconstruction.py evidence/context-card.md >evidence/grid.sha256
"$P" grid.py
"$P" -u evaluate.py arrays/dev arrays/bdev b
"$P" score.py arrays/bdev bdev
"$P" -u fit_bounded.py --smoke
"$P" -u fit_bounded.py
"$P" driver_at_c.py
"$P" history/evaluate.py arrays/dev arrays/cdev c
"$P" score.py arrays/cdev cdev
sha256sum evaluate.py calibrate.py evidence/calibration-card.md >evidence/calibrate.sha256
"$P" -u evaluate.py arrays/dev arrays/ddev d
"$P" score.py arrays/ddev ddev
"$P" -u compact.py val arrays/smalldev B
"$P" score.py arrays/smalldev/latent ldev
"$P" score.py arrays/smalldev/held hdev
"$P" independent_review.py arrays/dev dev
"$P" verify_bound.py arrays/dev arrays/cdev cdev
for role in dev test transfer
do
  if [ "$role" != dev ]; then bash external.sh "$role"; fi
  "$P" verify_context.py "arrays/$role" "arrays/b$role" "arrays/d$role" "$role"
done
"$P" direction_test.py
sha256sum -c --quiet evidence/frozen.sha256
bash evaluate_e.sh
for role in dev test transfer
do
  "$P" verify_retention.py "$role"
done
echo complete >log/ve.done
echo complete >log/repeat.done
