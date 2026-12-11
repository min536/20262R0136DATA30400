"""Offline-only P3-C / RetroMAE train16, catalog and DEV inputs. Run from the project root."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from reviewmatch.batching import pack_reviews
from reviewmatch.data import sha256_file
from reviewmatch.text import clean_for_encoder, combine_metadata_structured


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "project_release"
SPLIT = ROOT / "runs/bm25_baseline_20261028/split.json"
ARRAYS = ROOT / "prepared/ce_roberta_20261201_d150"
U50 = ROOT / "runs/u50_eval_validation_20261110/baseline/u50_dev.npz"
RO_BUNDLE = ROOT / "runs/aws_p3c_biencoder_20261202_retrieved/final_project/runs/aws_p3c_biencoder_20261201"
CATALOG_SHA = "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d"
NEGATIVES_SHA = "389ea18e7a18fd506216301c2f22cf4df64f4fd8e48afdcabcba62a686f0ff9d"
WIDTH = 256
TOKENIZER_ASSETS = {"config.json", "tokenizer.json", "tokenizer_config.json", "added_tokens.json",
                    "special_tokens_map.json", "vocab.txt", "vocab.json", "merges.txt"}
MODELS = {
    "roberta": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b", "mean"),
    "retromae": ("Shitao/RetroMAE", "b073144131b8a54d2d8237056197cf7c9e9406f7", "cls"),
}


def read_json(path):
    return json.loads(path.read_bytes())


def metadata(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def load_rows():
    split = read_json(SPLIT)
    if sha256_file(DATA / "train_gold.json") != split["source_train_sha256"]:
        raise ValueError("Gold data differs from the frozen split")
    questions = read_json(DATA / "train_gold.json")
    if sha256_file(DATA / "catalog.json") != CATALOG_SHA:
        raise ValueError("Catalog differs from the original row order and contents")
    catalog = read_json(DATA / "catalog.json")
    item_rows = {item["item_id"]: i for i, item in enumerate(catalog)}
    if len(catalog) != 50000 or len(item_rows) != 50000 or len(questions) != 20000:
        raise ValueError("Catalog or question row count differs from release")
    split_rows = {}
    for group, key, size in (("train", "train_query_ids", 16000), ("dev", "validation_query_ids", 4000)):
        indices = np.load(ARRAYS / f"{group}_query_rows.npy", allow_pickle=False)
        if indices.shape != (size,) or not np.all((indices >= 0) & (indices < len(questions))):
            raise ValueError("Invalid frozen query indices")
        rows = [questions[i] for i in indices]
        if [q["query_id"] for q in rows] != split[key] or len(set(split[key])) != size:
            raise ValueError("Frozen query order mismatch")
        gold = np.array([item_rows[q["item_id"]] for q in rows])
        np.testing.assert_array_equal(gold, np.load(ARRAYS / f"{group}_gold_rows.npy", allow_pickle=False))
        if group == "dev":
            with np.load(U50, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["query_ids"], split[key])
                np.testing.assert_array_equal(archive["gold"], gold)
        split_rows[group] = rows
    for key in ("item_id", "query_id"):
        if {q[key] for q in split_rows["train"]}.intersection(q[key] for q in split_rows["dev"]):
            raise ValueError("Training and DEV overlap")
    return {**split_rows, "catalog": catalog}


def token_identity(info):
    files = {name: digest for name, digest in info["files"].items() if name in TOKENIZER_ASSETS}
    return info["model_id"], info["revision"], files


def local_tokenizer(model_dir, name):
    model_id, revision, _ = MODELS[name]
    provenance = read_json(model_dir / "provenance.json")
    if (provenance["model_id"], provenance["revision"]) != (model_id, revision):
        raise ValueError("Unexpected offline model or revision")
    files = provenance["files"]
    if not files or any(Path(f).name != f or sha256_file(model_dir / f) != h for f, h in files.items()):
        raise ValueError("Local assets differ from provenance")
    # Reject extra files that could override the staged tokenizer.
    for filename in TOKENIZER_ASSETS:
        if (model_dir / filename).exists() and filename not in files:
            raise ValueError("Unbound asset in the local model directory")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    if any(i is None for i in (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id)):
        raise ValueError("Missing tokenizer special tokens")
    tok.model_max_length = 10**9
    return tok, provenance


def tokenize(rows, tokenizer, catalog=False):
    tokens = np.full((len(rows), WIDTH), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(len(rows), dtype=np.int32)
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        if catalog:
            texts = [combine_metadata_structured(item) for item in batch]
        else:
            if any(len(q["reviews"]) != 5 for q in batch):
                raise ValueError("Expected five reviews per query")
            texts = [review["text"] for q in batch for review in q["reviews"]]
        pieces = tokenizer([clean_for_encoder(t) for t in texts], add_special_tokens=False,
                           truncation=False, padding=False)["input_ids"]
        for i in range(len(batch)):
            packed = ([cls] + pieces[i][:WIDTH - 2] + [sep] if catalog
                      else pack_reviews(pieces[5 * i:5 * i + 5], WIDTH, cls, sep, "balanced5"))
            tokens[start + i, :len(packed)] = packed
            lengths[start + i] = len(packed)
    return tokens, lengths


def prepare(name, model_dir, output, dev_only):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "inputs"
        build_inputs(name, model_dir, stage, dev_only)
        stage.rename(output)


def build_inputs(name, model_dir, output, dev_only):
    tokenizer, provenance = local_tokenizer(model_dir, name)
    rows = load_rows()
    output.mkdir(exist_ok=False)
    groups = ("dev",) if dev_only else ("dev", "train", "catalog")
    sources = [DATA / "catalog.json", DATA / "train_gold.json", SPLIT, U50]
    for group in ("train", "dev"):
        sources.extend([ARRAYS / f"{group}_query_rows.npy", ARRAYS / f"{group}_gold_rows.npy"])
    for group in groups:
        records = rows[group]
        tokens, lengths = tokenize(records, tokenizer, catalog=(group == "catalog"))
        np.save(output / f"{group}_tokens.npy", tokens, allow_pickle=False)
        np.save(output / f"{group}_lengths.npy", lengths, allow_pickle=False)
        key = "item_id" if group == "catalog" else "query_id"
        np.save(output / f"{group}_ids.npy", np.asarray([r[key] for r in records]), allow_pickle=False)
    if not dev_only:
        pool_file = ARRAYS / "train_negative_pool.npy"
        gold = np.load(ARRAYS / "train_gold_rows.npy", allow_pickle=False)
        if sha256_file(pool_file) != NEGATIVES_SHA:
            raise ValueError("Frozen BM25F negatives changed")
        pool = np.load(pool_file, allow_pickle=False)
        if pool.shape != (16000, 99) or np.any((pool < 0) | (pool >= 50000)) or np.any(pool == gold[:, None]):
            raise ValueError("Invalid frozen training negatives")
        np.save(output / "train_gold_rows.npy", gold, allow_pickle=False)
        np.save(output / "train_negative_pool.npy", pool, allow_pickle=False)
        sources.append(pool_file)
    receipt = {"model": provenance, "pooling": MODELS[name][2], "groups": list(groups),
               "source_sha256": {str(p.relative_to(ROOT.parent)): sha256_file(p) for p in sources},
               "files": {p.name: sha256_file(p) for p in sorted(output.glob("*.npy"))}}
    metadata(output / "inputs.json", receipt)


def embed_group(encoder, prepared, group, pool, output, device, token_budget, max_batch, checkpoint_sha):
    from reviewmatch.neural import encode_sharded
    from reviewmatch.preparation import digest_object

    manifest = read_json(prepared / "inputs.json")
    if group not in manifest["groups"] or pool != manifest["pooling"]:
        raise ValueError("Requested group or pooling differs from the input binding")
    tokens_path = prepared / f"{group}_tokens.npy"
    lengths_path = prepared / f"{group}_lengths.npy"
    for path in (tokens_path, lengths_path, prepared / f"{group}_ids.npy"):
        if sha256_file(path) != manifest["files"][path.name]:
            raise ValueError("Token data changed")
    binding = digest_object({"inputs": manifest, "group": group, "pooling": pool, "weights": checkpoint_sha,
                             "token_budget": token_budget, "max_batch": max_batch})
    if output.exists() and not (output / "binding.json").exists():
        raise ValueError("Use a new embedding output or a bound, resumable output")
    return encode_sharded(encoder, np.load(tokens_path, mmap_mode="r"), np.load(lengths_path),
                          output, binding, device, token_budget, max_batch, 512)[pool]


def replay(prepared, output):
    import torch
    from p3c_extra_recall_diag import load_p3c_model

    device = torch.device("cpu")
    torch.set_num_threads(4)
    checkpoint = RO_BUNDLE / "checkpoint/weights_only.pt"
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != read_json(RO_BUNDLE / "training.json")["weights_only"]["sha256"]:
        raise ValueError("Frozen checkpoint checksum mismatch")
    model = load_p3c_model(device)
    embed_group(model, prepared, "dev", "mean", output, device, 3072, 12, checkpoint_sha)


def train_dev_only(model_dir, prepared, output, resume=False):
    """Local assets and prepared data only. Each GPU start needs separate authorization."""
    import torch
    from biencoder_p3c import BiEncoderWrapper, train_biencoder
    from reviewmatch.artifacts import seed_everything, write_json
    from reviewmatch.cross_encoder import load_encoder
    from reviewmatch.preparation import digest_object

    _, provenance = local_tokenizer(model_dir, "retromae")
    manifest = read_json(prepared / "inputs.json")
    if (token_identity(manifest["model"]) != token_identity(provenance)
            or manifest["groups"] != ["dev", "train", "catalog"] or manifest["pooling"] != "cls"):
        raise ValueError("Expected full, revision-matched RetroMAE inputs")
    for filename, digest in manifest["files"].items():
        if Path(filename).name != filename or sha256_file(prepared / filename) != digest:
            raise ValueError("Prepared input checksum mismatch")
    weights = {p.name for p in model_dir.iterdir() if p.name.endswith((".bin", ".safetensors", ".index.json"))}
    if not weights or not weights.issubset(provenance["files"]):
        raise ValueError("Stage official weight files with their hashes before training")
    if not torch.cuda.is_available():
        raise RuntimeError("This is the post-approval CUDA entry point")
    plan_file = ROOT / "configs/aws_biencoder_p3c.json"
    if sha256_file(plan_file) != "48060bbd11027ccd52908098e3d395442b3200dc7b80d321a2b17ddefbe2d6cb":
        raise ValueError("The archived RoBERTa training recipe changed")
    plan = read_json(plan_file)
    trial = dict(plan["trial"], fixed_microbatch=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def array(filename):
        return np.load(prepared / (filename + ".npy"), mmap_mode="r", allow_pickle=False)

    tokens = {"query": array("train_tokens"), "query_lengths": array("train_lengths"),
              "product": array("catalog_tokens"), "product_lengths": array("catalog_lengths")}
    groups = {"query_rows": np.arange(16000), "gold_rows": array("train_gold_rows"),
              "negative_pool": array("train_negative_pool")}
    seed_everything(plan["seed"])
    model = BiEncoderWrapper(load_encoder(model_dir), trial["gradient_checkpointing"], pooling="cls")
    binding = {"inputs": digest_object(manifest), "plan": plan, "trial": trial, "pooling": "cls",
               "weights": {f: provenance["files"][f] for f in sorted(weights)},
               "runtime": {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                           "cuda": torch.version.cuda, "transformers": version("transformers")},
               "code": {p.name: sha256_file(p) for p in (Path(__file__), ROOT / "operations/biencoder_p3c.py",
                        ROOT / "src/reviewmatch/neural.py", ROOT / "src/reviewmatch/cross_encoder.py")}}
    if resume:
        if read_json(output / "input_binding.json") != binding:
            raise ValueError("Cannot resume a different run")
    else:
        output.mkdir(exist_ok=False)
        metadata(output / "input_binding.json", binding)
    if (output / "training.json").exists():
        receipt = read_json(output / "training.json")
    else:
        model, receipt = train_biencoder(model, tokens, groups, trial, output / "checkpoint", device,
                                         digest_object(binding), plan["seed"])
        write_json(output / "training.json", receipt)
    if not receipt["complete"] or receipt["completed_steps"] != 375 or receipt["microbatch"] != 128:
        raise RuntimeError("Incomplete or unmatched training exposure")
    # Match the compact checkpoint used for the historical baseline.
    checkpoint = output / "checkpoint/weights_only.pt"
    digest = sha256_file(checkpoint)
    if digest != receipt["weights_only"]["sha256"]:
        raise ValueError("Compact checkpoint checksum mismatch")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model.to(device)
    for group in ("catalog", "dev"):
        embed_group(model.encoder, prepared, group, "cls", output / group, device,
                    plan["inference"]["token_budget"], plan["inference"]["max_batch_size"], digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--model", choices=MODELS, required=True)
    prep.add_argument("--model-dir", type=Path, required=True)
    prep.add_argument("--dev-only", action="store_true")
    prep.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("replay-roberta")
    check.add_argument("--prepared", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    train = sub.add_parser("train-dev", help="After GPU approval only; train16, catalog and DEV")
    train.add_argument("--model-dir", type=Path, required=True)
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--resume", action="store_true", help="Explicitly resume this bound run")
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.model, args.model_dir, args.out, args.dev_only)
    elif args.cmd == "replay-roberta":
        replay(args.prepared, args.out)
    else:
        train_dev_only(args.model_dir, args.prepared, args.out, args.resume)


if __name__ == "__main__":
    main()
