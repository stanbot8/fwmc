#!/usr/bin/env python3
"""Convert the public FlyWire v783 connectome release to FWMC binary format.

Source files (Zenodo 10.5281/zenodo.10676866, CC-BY 4.0; cite Dorkenwald et al.
2024 and Schlegel et al. 2024, Nature):
    proofread_root_ids_783.npy
    proofread_connections_783.feather
    per_neuron_neuropil_count_pre_783.feather
    per_neuron_neuropil_count_post_783.feather
    neuron_annotations.tsv  (Supplemental_file1_neuron_annotations.tsv from
                             github.com/flyconnectome/flywire_annotations)

Writes to --output:
    neurons.bin        [count:u32] [root_id:u64, x:f32, y:f32, z:f32, type:u8] * count
    synapses.bin       [count:u32] [pre:u32, post:u32, weight:f32, nt:u8] * count
    regions.bin        [region:u8] * neurons, in neurons.bin order
    region_labels.json region index -> neuropil name
    groups.tsv         group name, then space-separated neuron indices
    meta.json          counts and provenance

One synapses.bin row is one connected neuron pair, summed across neuropils, with
weight equal to its synapse count. Scale weights at run time, not here.

Coordinates are in micrometers, converted from FlyWire's 4x4x40 nm voxels.

Limitations of this release: cell types are only inferred from neurotransmitter,
and it covers the central brain only, with no ventral nerve cord.

Usage:
    python scripts/import_flywire_zenodo.py --input DIR --output DIR
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.feather as feather

NT_COLUMNS = ["ach_avg", "gaba_avg", "glut_avg", "da_avg", "ser_avg", "oct_avg"]
NT_NAMES = ["ACh", "GABA", "Glut", "DA", "5HT", "OA"]  # order matches NTType

# NTType index -> CellType, for neurotransmitters that imply a cell type.
TYPE_GENERIC = 0
TYPE_FROM_NT = {3: 6, 4: 13, 5: 14}  # DA -> kDAN_PAM, 5HT -> kSerotonergic, OA -> kOctopaminergic

NEURON_DTYPE = np.dtype([("root_id", "<u8"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("type", "u1")])
SYNAPSE_DTYPE = np.dtype([("pre", "<u4"), ("post", "<u4"), ("weight", "<f4"), ("nt", "u1")])

VOXEL_UM = {"pos_x": 0.004, "pos_y": 0.004, "pos_z": 0.04}

# Descending neuron types with reported walking roles, by group prefix.
# Names follow Sapkal et al. 2024, Supplementary Table 3: P9 is DNp09, BDN2 is DNg100, oDN1 is DNg97.
WALKING_DN_TYPES = {"forward": ["DNp09", "DNg100", "DNg97"], "backward": ["MDN"], "steer": ["DNa02", "DNb02"]}
STIMULUS_DN_TYPES = ["DNg100", "DNp09", "DNb08"]


def to_index(root_ids, sorted_ids):
    """Map root ids to neuron indices, failing on any id not in the proofread list."""
    idx = np.searchsorted(sorted_ids, root_ids)
    idx[idx == len(sorted_ids)] = 0
    if not np.array_equal(sorted_ids[idx], root_ids):
        raise ValueError("connection refers to a neuron outside the proofread list")
    return idx.astype(np.uint32)


def dominant_regions(input_dir, ids, labels):
    """Pick each neuron's region: the neuropil holding most of its pre and post synapses."""
    frames = []
    for name in ("pre", "post"):
        path = os.path.join(input_dir, f"per_neuron_neuropil_count_{name}_783.feather")
        table = feather.read_table(path)
        id_col = f"{name}_pt_root_id"
        kept = np.isin(table[id_col].to_numpy().astype(np.uint64), ids)
        roots = to_index(table[id_col].to_numpy().astype(np.uint64)[kept], ids)
        neuropils = table["neuropil"].to_pandas().to_numpy()[kept]
        codes = np.array([labels.setdefault(n, len(labels)) for n in neuropils], dtype=np.uint32)
        frames.append((roots, codes, table["count"].to_numpy()[kept]))

    roots = np.concatenate([f[0] for f in frames])
    codes = np.concatenate([f[1] for f in frames])
    counts = np.concatenate([f[2] for f in frames])
    if len(labels) > 255:
        raise ValueError("too many neuropils for a u8 region index")

    totals = np.zeros(len(ids) * len(labels), dtype=np.int64)
    np.add.at(totals, roots.astype(np.int64) * len(labels) + codes, counts)
    totals = totals.reshape(len(ids), len(labels))
    regions = totals.argmax(axis=1).astype(np.uint8)
    regions[totals.sum(axis=1) == 0] = 0  # index 0 is reserved for "unassigned"
    return regions


# Labellar sugar-sensing gustatory neurons, right side, from Shiu et al. 2024.
SUGAR_RIGHT_ROOT_IDS = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345, 720575940617000768,
    720575940630797113, 720575940632889389, 720575940621754367, 720575940621502051, 720575940640649691,
    720575940639332736, 720575940616885538, 720575940639198653, 720575940620900446, 720575940617937543,
    720575940632425919, 720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
MN9_ROOT_ID = 720575940660219265  # proboscis motor neuron; the same paper's main readout


def read_annotations(input_dir, ids):
    """Load the annotation table in neuron order; neurons missing from it are NaN rows."""
    columns = ["root_id", "pos_x", "pos_y", "pos_z", "flow", "super_class", "cell_type", "side"]
    table = pd.read_csv(os.path.join(input_dir, "neuron_annotations.tsv"), sep="\t", usecols=columns, low_memory=False)
    table["root_id"] = table["root_id"].astype(np.uint64)
    return table.set_index("root_id").reindex(ids)


def neuron_groups(annotations):
    """Build the neuron index lists the simulator uses for input and motor readout."""
    def indices(mask):
        return np.flatnonzero(np.asarray(mask))

    groups = {
        "sensory": indices(annotations["flow"] == "afferent"),
        "ascending": indices(annotations["super_class"] == "ascending"),
        "visual_system": indices(annotations["super_class"].isin(["optic", "visual_projection", "visual_centrifugal"])),
        # Some published ids are not in this release; those are simply left out.
        "sugar_right": indices(annotations.index.isin(np.array(SUGAR_RIGHT_ROOT_IDS, dtype=np.uint64))),
        "mn9": indices(annotations.index == np.uint64(MN9_ROOT_ID)),
    }
    descending = annotations["super_class"] == "descending"
    # Single descending types used as stimuli by the nerve cord tests, both sides.
    for cell_type in STIMULUS_DN_TYPES:
        groups[cell_type.lower()] = indices(descending & (annotations["cell_type"] == cell_type))
    for side, suffix in (("left", "left"), ("right", "right")):
        on_side = annotations["side"] == side
        groups[f"descending_{suffix}"] = indices(descending & on_side)
        for role, cell_types in WALKING_DN_TYPES.items():
            groups[f"{role}_{suffix}"] = indices(descending & on_side & annotations["cell_type"].isin(cell_types))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--extra-groups", help="tsv of more neuron groups to add: name, then neuron indices")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    ids = np.sort(np.load(os.path.join(args.input, "proofread_root_ids_783.npy"), allow_pickle=False))
    n = len(ids)

    table = feather.read_table(
        os.path.join(args.input, "proofread_connections_783.feather"),
        columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"] + NT_COLUMNS,
    )
    pre = to_index(table["pre_pt_root_id"].to_numpy().astype(np.uint64), ids)
    post = to_index(table["post_pt_root_id"].to_numpy().astype(np.uint64), ids)
    syn = table["syn_count"].to_numpy().astype(np.int64)
    source_synapses = int(syn.sum())

    # Each neuron releases its dominant transmitter across all its output synapses.
    # Rows with no prediction are NaN and do not count toward any transmitter.
    nt_scores = np.zeros((n, len(NT_COLUMNS)))
    for k, column in enumerate(NT_COLUMNS):
        probability = table[column].to_numpy(zero_copy_only=False)
        np.add.at(nt_scores[:, k], pre, np.nan_to_num(probability) * syn)
    neuron_nt = nt_scores.argmax(axis=1).astype(np.uint8)
    del table

    # Sum each pair across neuropils.
    key = pre.astype(np.uint64) * n + post
    unique_keys, inverse = np.unique(key, return_inverse=True)
    weights = np.zeros(len(unique_keys), dtype=np.int64)
    np.add.at(weights, inverse, syn)
    del key, inverse, pre, post

    synapses = np.zeros(len(unique_keys), dtype=SYNAPSE_DTYPE)
    synapses["pre"] = unique_keys // n
    synapses["post"] = unique_keys % n
    synapses["weight"] = weights
    synapses["nt"] = neuron_nt[synapses["pre"]]
    with open(os.path.join(args.output, "synapses.bin"), "wb") as f:
        np.array([len(synapses)], dtype="<u4").tofile(f)
        synapses.tofile(f)

    types = np.full(n, TYPE_GENERIC, dtype=np.uint8)
    for nt, cell_type in TYPE_FROM_NT.items():
        types[neuron_nt == nt] = cell_type
    neurons = np.zeros(n, dtype=NEURON_DTYPE)
    neurons["root_id"] = ids
    neurons["type"] = types

    annotations = read_annotations(args.input, ids)
    missing_positions = int(annotations["pos_x"].isna().sum())
    for voxel_column, axis in zip(VOXEL_UM, "xyz"):
        scaled = annotations[voxel_column].to_numpy() * VOXEL_UM[voxel_column]
        neurons[axis] = np.nan_to_num(scaled, nan=float(np.nanmean(scaled)))  # unannotated: brain center

    groups = neuron_groups(annotations)
    with open(os.path.join(args.output, "groups.tsv"), "w", encoding="utf-8") as f:
        for name, members in groups.items():
            f.write(name + "\t" + " ".join(map(str, members)) + "\n")
        if args.extra_groups:
            with open(args.extra_groups, encoding="utf-8") as extra:
                for line in extra:
                    if line.split("\t")[0] in groups:
                        raise ValueError("extra group repeats an existing name: " + line.split("\t")[0])
                    f.write(line)

    with open(os.path.join(args.output, "neurons.bin"), "wb") as f:
        np.array([n], dtype="<u4").tofile(f)
        neurons.tofile(f)

    labels = {"unassigned": 0}
    regions = dominant_regions(args.input, ids, labels)
    regions.tofile(os.path.join(args.output, "regions.bin"))
    with open(os.path.join(args.output, "region_labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(v): k for k, v in labels.items()}, f, indent=1)

    meta = {
        "source": "FlyWire v783, Zenodo 10.5281/zenodo.10676866, CC-BY 4.0",
        "neurons": n,
        "connected_pairs": int(len(synapses)),
        "synapses": source_synapses,
        "regions": len(labels),
        "nt_by_synapse": {
            NT_NAMES[k]: int(weights[neuron_nt[synapses["pre"]] == k].sum()) for k in range(len(NT_NAMES))
        },
        "neurons_missing_annotation": missing_positions,
        "groups": {name: len(members) for name, members in groups.items()},
    }
    with open(os.path.join(args.output, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
