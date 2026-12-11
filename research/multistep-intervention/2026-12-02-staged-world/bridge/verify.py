"""Replay all five held-out drug predictions per configuration from stored weights with NumPy/SciPy."""
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent


def normalize(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)


def main():
    results=json.loads((HERE/"scores.json").read_text())["stats"]
    errors=[]
    with np.load(HERE/"codec-and-slopes.npz") as weights, np.load(HERE/"predictions.npz") as predictions, np.load(HERE.parent/"drug/panel.npz") as data:
        ids=predictions["ids"]
        src=normalize(data["source"])
        dose=np.log10(1+data["labels"][:,5].astype(float))[:,None]/4
        time=data["labels"][:,3].astype(float)[:,None]/72
        fp=data["fp"][ids]
        act=np.column_stack([fp,fp*dose,dose,time,dose*time])
        assert np.array_equal(data["genes"],weights["genes"]) and np.allclose(predictions["y"],normalize(data["target"]))
        for arm in results:
            def codec(x,branch):
                prefix=arm+"_"+branch+"."
                a=x@weights[prefix+"0.weight"].T+weights[prefix+"0.bias"]
                return (a*ndtr(a))@weights[prefix+"2.weight"].T+weights[prefix+"2.bias"]
            z=codec((src-weights["center"])/weights["scale"],"encoder")
            for inherit in ("0","1"):
                key=arm+inherit
                truth=predictions["sequence_truth"]
                for variant,v in results[arm][inherit]["seq"].items():
                    pred=predictions[key+"_"+variant]
                    check=np.sqrt(np.mean((pred-truth)**2,axis=-1)).mean((0,1))
                    contrast=np.sqrt(np.mean((np.diff(pred,axis=2)-np.diff(truth,axis=1))**2,axis=-1)).mean()
                    assert np.allclose(check,v["arms"]) and np.isclose(contrast,v["contrast"])
                for fold in range(5):
                    def get(k):
                        return weights[key+f"_fold{fold}_"+k]
                    q=ids%5==fold
                    features=np.column_stack([(z[q]-get("mz"))/get("sz"),(act[q]-get("ma"))/get("sa")])
                    future=z[q]+(get("bias")+(features-get("dm"))@get("w"))*get("sz")
                    replay=src[q]+(codec(future,"decoder")-codec(z[q],"decoder"))*weights["scale"]
                    errors.append(float(np.max(np.abs(replay-predictions[key+"_wells"][q]))))
    assert max(errors)<1e-4, max(errors)
    print("30 checkpoint replays, 24 sequential summaries; largest coordinate deviation",max(errors))


if __name__=="__main__":
    main()
