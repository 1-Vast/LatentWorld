set -eu
source env.sh
sha256sum spectral.py check_spectral.py fit_spectral.py eval_spectral.py evaluate_f.sh evidence/spectral-card.md >evidence/spectral.sha256
"$P" check_spectral.py
"$P" fit_spectral.py
for tag in dev test transfer
do
    "$P" -u eval_spectral.py "$tag"
    for part in f fl fh
    do
        "$P" score.py "studies/$part$tag" "$part$tag"
    done
done
echo ok >log/f.done
