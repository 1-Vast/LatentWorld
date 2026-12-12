set -eu
source env.sh
tag="$1"
test "$tag" = dev || test "$tag" = test || test "$tag" = transfer
"$P" -u evaluate_g.py "$tag"
for part in g gl gh
do
    "$P" score.py "studies/$part$tag" "$part$tag"
done
echo ok >"log/g_$tag.done"
