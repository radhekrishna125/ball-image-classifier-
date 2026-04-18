import urllib.request
import time
import os
from pathlib import Path


# CONFIGURATION

BASE_URL       = "https://loremflickr.com/320/240/"
IMAGES_PER_CLASS = 150      # Recommended minimum for decent accuracy
DELAY          = 1.5        # Seconds between downloads (avoid rate limit)
BASE_DIR       = Path('.')  # Current directory


# BALL TYPES AND THEIR SEARCH KEYWORDS

ball_classes = {
    'baseball':   'baseball',
    'cricket':    'cricket+ball',
    'volleyball': 'volleyball',
    'pool':       'pool+ball+billiard',
    'tennis':     'tennis+ball',
}


# CREATE FOLDERS IF THEY DON'T EXIST

def create_folders(base_dir, classes):
    print("=" * 60)
    print("CREATING FOLDERS")
    print("=" * 60)
    for folder in classes:
        folder_path = base_dir / folder
        folder_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {folder}/")



# COUNT EXISTING IMAGES

def count_existing_images(folder_path):
    return len(
        list(folder_path.glob('*.jpg')) +
        list(folder_path.glob('*.jpeg')) +
        list(folder_path.glob('*.png'))
    )



# DOWNLOAD IMAGES FOR ONE CLASS

def download_class_images(folder, keyword, base_dir, total, delay):
    folder_path = base_dir / folder
    existing    = count_existing_images(folder_path)

    print(f"\n  Downloading '{folder}' images ...")
    print(f"  Already have : {existing} images")
    print(f"  Will download: {total} more")

    success = 0
    fail    = 0

    for i in range(1, total + 1):
        # Add random seed to URL so each image is different
        url      = f"{BASE_URL}{keyword}?random={i}"
        filename = f"{folder}_{existing + i:04d}.jpg"
        filepath = folder_path / filename

        # Skip if file already exists
        if filepath.exists():
            print(f"    [{i}/{total}] Skipped (already exists): {filename}")
            success += 1
            continue

        try:
            urllib.request.urlretrieve(url, filepath)

            # Verify file is not empty/corrupt
            if filepath.stat().st_size < 1000:
                filepath.unlink()  # Delete if too small (likely failed)
                print(f"    [{i}/{total}]   Skipped (file too small): {filename}")
                fail += 1
            else:
                print(f"    [{i}/{total}] ✓ Downloaded: {filename}")
                success += 1

        except Exception as e:
            print(f"    [{i}/{total}]  Failed: {filename} → {e}")
            fail += 1

        time.sleep(delay)

    return success, fail



# PRINT FINAL SUMMARY

def print_summary(base_dir, classes):
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    total_images = 0
    all_ready    = True

    for folder in classes:
        folder_path = base_dir / folder
        count       = count_existing_images(folder_path)
        total_images += count
        status = "✅" if count >= 100 else "⚠️  (need more)"
        print(f"  {folder:<15}: {count:>4} images  {status}")
        if count < 100:
            all_ready = False

    print(f"\n  Total images : {total_images}")

    if all_ready:
        print("\n   Dataset ready! You can now run ball_classifier.py")
    else:
        print("\n    Some classes need more images.")
        print("     Re-run this script or add images manually.")



# MAIN

def main():
    print("=" * 60)
    print("BALL IMAGE DOWNLOADER")
    print("=" * 60)
    print(f"  Classes      : {list(ball_classes.keys())}")
    print(f"  Images/class : {IMAGES_PER_CLASS}")
    print(f"  Total target : {IMAGES_PER_CLASS * len(ball_classes)}")
    print(f"  Save location: {BASE_DIR.resolve()}")

    # Step 1 — Create folders
    create_folders(BASE_DIR, ball_classes)

    # Step 2 — Download images for each class
    print("\n" + "=" * 60)
    print("DOWNLOADING IMAGES")
    print("=" * 60)

    total_success = 0
    total_fail    = 0

    for folder, keyword in ball_classes.items():
        success, fail = download_class_images(
            folder, keyword, BASE_DIR, IMAGES_PER_CLASS, DELAY
        )
        total_success += success
        total_fail    += fail

    # Step 3 — Print summary
    print_summary(BASE_DIR, ball_classes)

    print("\n" + "=" * 60)
    print(f"   Download complete!")
    print(f"  Successful : {total_success}")
    print(f"  Failed     : {total_fail}")
    print("=" * 60)


if __name__ == '__main__':
    main()
