#!/usr/bin/env python3
"""
tif_to_png_s3.py

- Reads a manifest file on S3 containing TIFF URLs (one per line).
- Converts each TIFF to a PNG (RGBA) and uploads it to the same S3 folder/key name with `.png`.
- Creates a backup of the original manifest and then updates the manifest to reference .png files.

Usage:
    python tif_to_png_s3.py manifest-url "https://geotif-for-geospatial.s3.eu-north-1.amazonaws.com/lossyear_tiffs/lossyear.txt" aws-region eu-north-1 threads 4
"""

import argparse
import boto3
import botocore
import io
import os
import sys
import time
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image
import rasterio
from rasterio.io import MemoryFile
from tqdm import tqdm

# Default mapping: integer value -> (R,G,B,A)
DEFAULT_LUT = {
    0: (0, 0, 0, 0),          # transparent => no loss
    1: (0, 255, 255, 255),    # cyan  (2024)
    2: (255, 50, 50, 255),    # red   (2023-2020)
    3: (255, 165, 0, 255),    # orange(2015-2010)
    4: (255, 255, 0, 255),    # yellow(2005-2001)
    # Add more mappings here if your tiff has specific codes for years
}

# When value not in LUT, we use transparent (or you can choose grayscale)
DEFAULT_UNMAPPED_BEHAVIOR = "transparent"  # "transparent" or "grayscale"


def parse_s3_url(url):
    """Return (bucket, key) for an s3 url (https://bucket.s3.region.amazonaws.com/key)"""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("Unsupported URL scheme for S3 URL: " + url)
    host_parts = p.netloc.split(".")
    if host_parts[1:] and host_parts[1] == "s3":
        # virtual-hosted–style: bucket.s3.region.amazonaws.com
        bucket = host_parts[0]
        key = p.path.lstrip("/")
    else:
        # path-style (or other). Try split first path segment as bucket.
        parts = p.path.lstrip("/").split("/", 1)
        if len(parts) == 1:
            raise ValueError("Cannot parse S3 URL (no key): " + url)
        bucket, key = parts[0], parts[1]
    return bucket, key


def s3_object_exists(s3_client, bucket, key):
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except botocore.exceptions.ClientError as e:
        if e.response['Error']['Code'] in ("404", "NotFound", "403"):
            return False
        raise


def read_manifest_s3(s3_client, manifest_bucket, manifest_key) -> list:
    obj = s3_client.get_object(Bucket=manifest_bucket, Key=manifest_key)
    txt = obj['Body'].read().decode('utf-8')
    lines = [line.strip() for line in txt.splitlines() if line.strip()]
    return lines


def backup_manifest_s3(s3_client, bucket, key):
    backup_key = key + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    copy_source = {"Bucket": bucket, "Key": key}
    s3_client.copy(copy_source, bucket, backup_key)
    print(f"Backed up manifest {key} -> {backup_key}")
    return backup_key


def upload_manifest_s3(s3_client, bucket, key, lines: list):
    body = "\n".join(lines) + "\n"
    s3_client.put_object(Bucket=bucket, Key=key, Body=body.encode("utf-8"), ContentType="text/plain")
    print(f"Updated manifest uploaded to s3://{bucket}/{key}")


def convert_tiff_bytes_to_png_bytes(tiff_bytes: bytes,
                                   lut=DEFAULT_LUT,
                                   unmapped_behavior=DEFAULT_UNMAPPED_BEHAVIOR) -> bytes:
    """
    Convert a tiff (as bytes) to a PNG bytes in RGBA using the LUT.
    This reads the first band.
    """
    with MemoryFile(tiff_bytes) as mem:
        with mem.open() as ds:
            # Read first band
            band1 = ds.read(1)  # numpy array (H,W)
            # handle nodata if present
            nodata = ds.nodatavals[0]
            h, w = band1.shape

            rgba = np.zeros((h, w, 4), dtype=np.uint8)

            # If data is floating, round or scale as needed. We'll cast to int.
            arr_int = band1
            if np.issubdtype(band1.dtype, np.floating):
                # If floating with 0..1 range, scale to 0..255; otherwise round
                maxv = np.nanmax(band1)
                if maxv <= 1.0:
                    arr_int = (band1 * 255).astype(np.uint8)
                else:
                    arr_int = np.round(band1).astype(np.int32)
            else:
                arr_int = band1.astype(np.int32)

            unique_vals = np.unique(arr_int[~np.isnan(arr_int)]) if np.issubdtype(arr_int.dtype, np.floating) else np.unique(arr_int)

            # Fill with mapping
            for val in unique_vals:
                # nodata skip
                if nodata is not None and val == nodata:
                    continue
                # convert numpy scalar to python int
                ival = int(val)
                mask = (arr_int == val)
                if ival in lut:
                    r, g, b, a = lut[ival]
                    rgba[mask, 0] = r
                    rgba[mask, 1] = g
                    rgba[mask, 2] = b
                    rgba[mask, 3] = a
                else:
                    if unmapped_behavior == "grayscale":
                        # Map value to grayscale (normalize by max)
                        # Prevent divide by zero
                        vmax = unique_vals.max() if unique_vals.size > 0 else 1
                        gray_val = int(255 * (ival / max(1, int(vmax))))
                        rgba[mask, 0:3] = gray_val
                        rgba[mask, 3] = 255
                    else:
                        # transparent
                        rgba[mask, 3] = 0

            # nodata -> transparent
            if nodata is not None:
                nodata_mask = (arr_int == nodata)
                rgba[nodata_mask, 3] = 0

            # Create PNG bytes via PIL
            img = Image.fromarray(rgba, mode="RGBA")
            out = io.BytesIO()
            img.save(out, format="PNG", optimize=True)
            out.seek(0)
            return out.getvalue()


def process_single_tif(s3_client, tif_url, lut=DEFAULT_LUT, unmapped_behavior=DEFAULT_UNMAPPED_BEHAVIOR, skip_if_png_exists=True):
    try:
        bucket, key = parse_s3_url(tif_url)
    except Exception:
        # If URL not s3-style, bail
        print(f"Skipping non-s3 URL: {tif_url}")
        return tif_url, False, "non-s3"

    # compute png key: same key but .png extension
    base, ext = os.path.splitext(key)
    png_key = base + ".png"

    # check if already exists
    if skip_if_png_exists and s3_object_exists(s3_client, bucket, png_key):
        return tif_url, True, "exists"

    # get tiff bytes
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        tiff_bytes = obj['Body'].read()
    except Exception as e:
        return tif_url, False, f"get_object_failed: {e}"

    # convert
    try:
        png_bytes = convert_tiff_bytes_to_png_bytes(tiff_bytes, lut=lut, unmapped_behavior=unmapped_behavior)
    except Exception as e:
        return tif_url, False, f"convert_failed: {e}"

    # upload png
    try:
        s3_client.put_object(Bucket=bucket, Key=png_key, Body=png_bytes, ContentType="image/png")
    except Exception as e:
        return tif_url, False, f"upload_failed: {e}"

    return tif_url, True, "converted"


def main(manifest_url, region="eu-north-1", threads=4, replace_manifest=True):
    s3 = boto3.client("s3", region_name=region)

    # parse manifest s3 location
    manifest_bucket, manifest_key = parse_s3_url(manifest_url)
    print(f"Manifest -> s3://{manifest_bucket}/{manifest_key}")

    # read manifest lines
    lines = read_manifest_s3(s3, manifest_bucket, manifest_key)
    print(f"Loaded manifest with {len(lines)} lines")

    # Process with ThreadPoolExecutor
    results = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = {ex.submit(process_single_tif, s3, line): line for line in lines}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Converting"):
            line = futures[fut]
            try:
                tif_url, ok, reason = fut.result()
                results.append((tif_url, ok, reason))
            except Exception as e:
                results.append((line, False, f"exception:{e}"))

    # Summary
    success = [r for r in results if r[1]]
    failed = [r for r in results if not r[1]]
    print(f"Success: {len(success)}, Failed: {len(failed)}")

    # If requested, backup & update manifest
    if replace_manifest:
        backup_manifest_s3(s3, manifest_bucket, manifest_key)
        new_lines = []
        for line in lines:
            # Only replace .tif or .tiff -> .png, keep other lines intact
            new_line = line
            if line.lower().endswith(".tif") or line.lower().endswith(".tiff"):
                new_line = line.rsplit(".", 1)[0] + ".png"
            new_lines.append(new_line)
        upload_manifest_s3(s3, manifest_bucket, manifest_key, new_lines)

    # Print failures
    if failed:
        print("Failed items:")
        for f in failed:
            print(f" - {f[0]} -> {f[2]}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert TIFFs listed in S3 manifest to PNG and update manifest")
    parser.add_argument("--manifest-url", required=True, help="Full https S3 URL to manifest file (one URL per line)")
    parser.add_argument("--aws-region", default="eu-north-1")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-replace-manifest", dest="replace_manifest", action="store_false")
    args = parser.parse_args()
    main(args.manifest_url, region=args.aws_region, threads=args.threads, replace_manifest=args.replace_manifest)
