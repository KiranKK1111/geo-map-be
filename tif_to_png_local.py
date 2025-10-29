#!/usr/bin/env python3
"""
tif_to_png_local_reprojected.py

Converts all .tif files in a folder to .png (RGBA) with optional reprojection to EPSG:3857.
Also writes a JSON manifest containing geographic bounding boxes for each PNG.
conda activate cogenv
(cogenv) PS D:\Projects\geo-map-be> python tif_to_png_local.py --input-dir "D:\Projects\geo-map\public\geo-tiff" --output-dir "D:\Projects\geo-map\public\geo-png" --base-url "http://localhost:3000/geo-png" --target-crs EPSG:3857 --threads 8
"""

import argparse
import os
import json
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

DEFAULT_LUT = {
    0: (0, 0, 0, 0),
    1: (0, 255, 255, 255),
    2: (255, 50, 50, 255),
    3: (255, 165, 0, 255),
    4: (255, 255, 0, 255),
}

DEFAULT_UNMAPPED_BEHAVIOR = "transparent"


def reproject_to_target_crs(src_ds, target_crs="EPSG:3857"):
    """Reproject a rasterio dataset in memory to the target CRS."""
    if src_ds.crs and src_ds.crs.to_string() == target_crs:
        return src_ds.read(1), src_ds.transform, src_ds.bounds, src_ds.crs

    transform, width, height = calculate_default_transform(
        src_ds.crs, target_crs, src_ds.width, src_ds.height, *src_ds.bounds
    )

    dst_data = np.empty((height, width), dtype=src_ds.dtypes[0])

    reproject(
        source=rasterio.band(src_ds, 1),
        destination=dst_data,
        src_transform=src_ds.transform,
        src_crs=src_ds.crs,
        dst_transform=transform,
        dst_crs=target_crs,
        resampling=Resampling.nearest,
    )

    left, bottom = transform * (0, height)
    right, top = transform * (width, 0)
    bounds = rasterio.coords.BoundingBox(left, bottom, right, top)

    return dst_data, transform, bounds, target_crs


def convert_tiff_to_png(tif_path, png_path, target_crs="EPSG:3857",
                        lut=DEFAULT_LUT, unmapped_behavior=DEFAULT_UNMAPPED_BEHAVIOR):
    """Convert TIFF to PNG (RGBA) with reprojection, returning bounding box."""
    try:
        with rasterio.open(tif_path) as ds:
            data, transform, bounds, crs = reproject_to_target_crs(ds, target_crs)

            bbox_list = [bounds.left, bounds.top, bounds.right, bounds.bottom]

            # Downscale large rasters for PNG output
            scale_factor = max(data.shape[1] / 2000, data.shape[0] / 2000, 1)
            if scale_factor > 1:
                new_height = int(data.shape[0] / scale_factor)
                new_width = int(data.shape[1] / scale_factor)
                data = np.array(
                    Image.fromarray(data).resize((new_width, new_height), resample=Image.BILINEAR)
                )

            rgba = np.zeros((data.shape[0], data.shape[1], 4), dtype=np.uint8)
            arr_int = np.round(data).astype(np.int32)

            unique_vals = np.unique(arr_int)
            for val in unique_vals:
                if ds.nodatavals[0] is not None and val == ds.nodatavals[0]:
                    continue
                mask = arr_int == val
                if val in lut:
                    rgba[mask] = lut[val]
                else:
                    if unmapped_behavior == "grayscale":
                        gray = int(255 * (val / max(unique_vals.max(), 1)))
                        rgba[mask] = (gray, gray, gray, 255)
                    else:
                        rgba[mask, 3] = 0

            os.makedirs(os.path.dirname(png_path), exist_ok=True)
            Image.fromarray(rgba, mode="RGBA").save(png_path, format="PNG", optimize=True)

            return True, bbox_list

    except Exception as e:
        return False, str(e)


def main(input_dir, output_dir, base_url, target_crs, threads):
    tifs = [f for f in os.listdir(input_dir) if f.lower().endswith(".tif")]
    print(f"Found {len(tifs)} .tif files in {input_dir}")

    results = []
    manifest_entries = []

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = {
            ex.submit(
                convert_tiff_to_png,
                os.path.join(input_dir, tif),
                os.path.join(output_dir, os.path.splitext(tif)[0] + ".png"),
                target_crs
            ): tif
            for tif in tifs
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Converting"):
            tif = futures[fut]
            ok, result = fut.result()
            results.append((tif, ok, result))

    success = [r for r in results if r[1]]
    failed = [r for r in results if not r[1]]

    print(f"✅ Success: {len(success)}, ❌ Failed: {len(failed)}")
    if failed:
        print("Failed files:")
        for tif, _, msg in failed:
            print(f" - {tif}: {msg}")

    for tif, ok, bbox_or_msg in results:
        if ok:
            png_filename = os.path.splitext(tif)[0] + ".png"
            manifest_entries.append({
                "filename": png_filename,
                "url": f"{base_url}/{png_filename}",
                "bbox": bbox_or_msg,
                "crs": target_crs
            })

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "local_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest_entries, f, indent=2)

    print(f"📝 JSON manifest written to {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert local TIFFs to PNGs (RGBA) with EPSG:3857 reprojection")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-url", default="http://localhost:3000/geo-png")
    parser.add_argument("--target-crs", default="EPSG:3857", help="Target CRS for reprojection (default: EPSG:3857)")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    main(args.input_dir, args.output_dir, args.base_url, args.target_crs, args.threads)
