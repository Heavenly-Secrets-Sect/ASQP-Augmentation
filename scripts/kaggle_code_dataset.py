"""Create the private Kaggle dataset asqp-code-<sha7> (code + data of the checked-out commit) for offline sessions.

    KAGGLE_API_TOKEN=<token of the owner> python3 scripts/kaggle_code_dataset.py --owner kit2003 --share hectors18

Used by .github/workflows/kaggle-run.yml before the bot is called: sessions of an offline round (kaggle-run.yml `offline:`)
read their code from this dataset because the notebook has no Internet. Idempotent: an existing dataset is left alone.
The dataset stays private; --share adds readers (Kaggle usernames) through the Python API, since `kaggle datasets metadata
--update` fails on the collaborator role and, without isPrivate, would make the dataset public (that cannot be undone).
"""
import argparse
import importlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--share", nargs="*", default=[])
    ap.add_argument("--prefix", default="asqp-code")
    ap.add_argument("--also", nargs="*", default=[], help="other datasets of the owner (wheels) to share with the same readers; they must exist and stay private")
    a = ap.parse_args()
    sha = run(["git", "rev-parse", "HEAD"]).strip()
    slug = f"{a.prefix}-{sha[:7]}"
    ref = f"{a.owner}/{slug}"
    state = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True)
    exists = state.returncode == 0 and "ready" in state.stdout
    if exists:
        print(f"{ref} exists, kept")
    d = Path(tempfile.mkdtemp())
    if not exists:
        create(a, d, sha, slug, ref)
    share(a, ref, slug)
    for other in a.also:  # the sessions mount these datasets too: a reader who cannot see one gets a notebook without it (403 is silent), as happened with the Unsloth wheels
        oref = other if "/" in other else f"{a.owner}/{other}"
        meta = Path(tempfile.mkdtemp())
        subprocess.run(["kaggle", "datasets", "metadata", oref, "-p", str(meta)], capture_output=True, text=True)
        try:
            m = json.load(open(meta / "dataset-metadata.json"))
            private = (m.get("info") or m).get("isPrivate") is True  # `kaggle datasets metadata` nests the fields under "info"
        except (OSError, ValueError):
            private = False
        if private:  # a public dataset needs no sharing, and its metadata must not be rewritten (public cannot go back to private)
            share(a, oref, oref.split("/")[-1])
        else:
            print(f"{oref}: public or not readable, left alone")


def create(a, d, sha, slug, ref):
    tar = subprocess.Popen(["git", "archive", "HEAD"], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(d)], stdin=tar.stdout, check=True)
    (d / "COMMIT").write_text(sha)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": ref, "licenses": [{"name": "other"}], "isPrivate": True}))
    print(run(["kaggle", "datasets", "create", "-p", str(d), "-r", "zip"]))
    for _ in range(60):
        out = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True).stdout
        if "ready" in out:
            break
        time.sleep(10)
    else:
        sys.exit(f"{ref} not ready after 10 minutes")


def share(a, ref, slug):
    if a.share:
        from kagglesdk.users.types.users_enums import CollaboratorType
        m = importlib.import_module("kaggle.api.kaggle_api_extended")
        api = m.KaggleApi()
        api.authenticate()

        def nc(name, role):
            u = m.DatasetCollaborator()
            u.username, u.role = name, CollaboratorType[role]
            return u

        m.KaggleApi._new_collaborator = staticmethod(nc)
        meta = Path(tempfile.mkdtemp())
        (meta / "dataset-metadata.json").write_text(json.dumps({"id": ref, "title": slug, "isPrivate": True, "licenses": [{"name": "other"}],
                                                                "collaborators": [{"username": u, "role": "READER"} for u in a.share]}))
        api.dataset_metadata_update(ref, str(meta))
        print("shared with", a.share)


if __name__ == "__main__":
    main()
