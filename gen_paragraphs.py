import os
import random
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def collect_line_texts(data_root='data'):
    """Collect all text lines from any .txt files under data_root."""
    lines = []
    for root, _, files in os.walk(data_root):
        for f in files:
            if f.lower().endswith('.txt'):
                p = os.path.join(root, f)
                try:
                    with open(p, 'r', encoding='utf-8') as fh:
                        txt = fh.read().strip()
                        if txt:
                            # split into lines if file contains multiple lines
                            for l in txt.splitlines():
                                s = l.strip()
                                if s:
                                    lines.append(s)
                except Exception:
                    continue

    # Fallback: if no .txt under data_root, try the repo `example` folder (common small samples)
    if not lines:
        example_dir = os.path.join(os.path.dirname(__file__), 'example')
        if os.path.isdir(example_dir):
            for f in os.listdir(example_dir):
                if f.lower().endswith('.txt'):
                    p = os.path.join(example_dir, f)
                    try:
                        with open(p, 'r', encoding='utf-8') as fh:
                            for l in fh.read().splitlines():
                                s = l.strip()
                                if s:
                                    lines.append(s)
                    except Exception:
                        continue

    return lines


def pick_noise_words(lines, max_words=3):
    """Return a small list of random words sampled from provided lines."""
    words = []
    for l in lines:
        for w in l.split():
            w = w.strip()
            if w:
                words.append(w)
    if not words:
        return []
    k = min(len(words), max_words)
    return random.sample(words, k)


def render_paragraph(lines, img_w=1024, margin=20, font=None, line_spacing=6, bg=255, fg=0):
    """Render lines to a grayscale PIL image and return image and list of bboxes per line.

    Returns: image (PIL.Image), bboxes: list of (x, y, w, h, text)
    """
    if font is None:
        font = ImageFont.load_default()

    # measure height
    draw_tmp = ImageDraw.Draw(Image.new('L', (10, 10)))
    line_heights = [draw_tmp.textbbox((0, 0), l, font=font)[3] - draw_tmp.textbbox((0, 0), l, font=font)[1] for l in lines]
    total_h = sum(line_heights) + line_spacing * (len(lines) - 1) + 2 * margin

    img_h = max(total_h, 64)
    img = Image.new('L', (img_w, int(img_h)), color=bg)
    draw = ImageDraw.Draw(img)

    x = margin
    y = margin
    bboxes = []
    for l in lines:
        bbox = draw.textbbox((x, y), l, font=font)
        left, top, right, bottom = bbox
        w = right - left
        h = bottom - top
        draw.text((x, y), l, fill=fg, font=font)
        bboxes.append((left, top, w, h, l))
        y += h + line_spacing

    return img, bboxes


def save_yolo_labels(bboxes, img_size, out_path):
    """Save YOLO-format labels for one image.

    Each line: class x_center y_center w h  (normalized)
    We use class 0 for text lines.
    """
    img_w, img_h = img_size
    lines = []
    for left, top, w, h, txt in bboxes:
        x_center = (left + w / 2.0) / img_w
        y_center = (top + h / 2.0) / img_h
        nw = w / img_w
        nh = h / img_h
        lines.append(f"0 {x_center:.6f} {y_center:.6f} {nw:.6f} {nh:.6f}")

    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))


def generate_paragraph_dataset(out_dir='generated_paragraphs', data_root='data', num_images=100, min_lines=3, max_lines=8,
                               img_w=1024, font_path=None, font_size=20, noise_prob=0.3, seed=42):
    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, 'images')
    yolo_dir = os.path.join(out_dir, 'labels_yolo')
    crops_dir = os.path.join(out_dir, 'lines')
    meta_path = os.path.join(out_dir, 'meta.json')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(yolo_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    lines_pool = collect_line_texts(data_root)
    if not lines_pool:
        print('No lines found under', data_root)
        return

    if font_path and os.path.isfile(font_path):
        font = ImageFont.truetype(font_path, font_size)
    else:
        font = ImageFont.load_default()

    metadata = {'items': []}
    for i in range(num_images):
        n_lines = random.randint(min_lines, max_lines)
        chosen = random.choices(lines_pool, k=n_lines)

        # insert noise words randomly between lines
        augmented = []
        for l in chosen:
            augmented.append(l)
            if random.random() < noise_prob:
                nw = pick_noise_words(lines_pool, max_words=2)
                if nw:
                    augmented.append(' '.join(nw))

        img, bboxes = render_paragraph(augmented, img_w=img_w, font=font)
        img_name = f'para_{i:06d}.png'
        img_path = os.path.join(images_dir, img_name)
        img.save(img_path)

        # save yolo labels
        yolo_path = os.path.join(yolo_dir, os.path.splitext(img_name)[0] + '.txt')
        save_yolo_labels(bboxes, img.size, yolo_path)

        # save crops and per-crop text files (line-level) compatible with dataset.get_labels()
        item_entries = []
        for j, (left, top, w, h, txt) in enumerate(bboxes):
            # crop and save
            pad = 2
            l = max(0, int(left - pad))
            t = max(0, int(top - pad))
            r = min(img.size[0], int(left + w + pad))
            b = min(img.size[1], int(top + h + pad))
            crop = img.crop((l, t, r, b))
            crop_name = f'para_{i:06d}_line_{j:03d}.png'
            crop_path = os.path.join(crops_dir, crop_name)
            crop.save(crop_path)
            # save text file next to crop (dataset.get_labels expects .txt for each image)
            with open(os.path.splitext(crop_path)[0] + '.txt', 'w', encoding='utf-8') as fh:
                fh.write(txt)

            item_entries.append({'crop': crop_name, 'text': txt, 'bbox': [l, t, r, b]})

        metadata['items'].append({'image': img_name, 'yolo': os.path.basename(yolo_path), 'lines': item_entries})

    with open(meta_path, 'w', encoding='utf-8') as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    print('Generated', num_images, 'paragraph images in', out_dir)

    # write a simple .ln file listing all generated crop image filenames (one per line)
    flist_path = os.path.join(out_dir, 'train.ln')
    all_crops = sorted([f for f in os.listdir(crops_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    with open(flist_path, 'w', encoding='utf-8') as fh:
        for fn in all_crops:
            fh.write(fn + '\n')

    print('Wrote file list', flist_path)


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description='Generate paragraph images from line pool')
    p.add_argument('--out', default='generated_paragraphs')
    p.add_argument('--data', default='data')
    p.add_argument('--num', type=int, default=100)
    p.add_argument('--min', type=int, default=3)
    p.add_argument('--max', type=int, default=8)
    p.add_argument('--imgw', type=int, default=1024)
    p.add_argument('--font', default=None)
    p.add_argument('--fontsize', type=int, default=20)
    p.add_argument('--noise', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    generate_paragraph_dataset(out_dir=args.out, data_root=args.data, num_images=args.num,
                               min_lines=args.min, max_lines=args.max, img_w=args.imgw,
                               font_path=args.font, font_size=args.fontsize, noise_prob=args.noise,
                               seed=args.seed)
