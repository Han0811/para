import os
from PIL import Image, ImageDraw, ImageFont
import torch
from utils import utils


def decode_logits(converter, logits, device):
    # logits: (N, T, nb_cls)
    preds = logits.float()
    _, preds_index = preds.max(2)
    preds_index = preds_index.transpose(1, 0).contiguous().view(-1)
    # preds_size: all sequences length T
    preds_size = torch.IntTensor([preds.size(1)] * preds.size(0)).to(device)
    texts = converter.decode(preds_index.data, preds_size.data)
    return texts


def predict_page(model, image_path, device='cpu', conf=0.35, iou=0.5, converter=None):
    """Run UnifiedHTR on a single page image and return list of (bbox, text, score).

    bbox format: [x1, y1, x2, y2]
    """
    img = Image.open(image_path).convert('L')
    img_t = torch.from_numpy((__import__('numpy').array(img, dtype='float32') / 255.0)).unsqueeze(0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        boxes, score, logits = model(img_t, conf=conf, iou=iou)

        results = []
        if boxes is None or len(boxes) == 0:
            return results

        boxes = boxes.cpu()
        if logits is not None and converter is not None:
            texts = decode_logits(converter, logits.cpu(), device)
        else:
            texts = [''] * len(boxes)

        # pair boxes, scores and texts. score may be per-box float or tensor
        if score is None:
            scores = [None] * len(boxes)
        else:
            scores = score.cpu().tolist()

        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in b]
            results.append({'bbox': [x1, y1, x2, y2], 'text': texts[i] if i < len(texts) else '', 'score': scores[i] if i < len(scores) else None})

    return results


def visualize_page_prediction(image_path, results, out_path=None):
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for r in results:
        x1, y1, x2, y2 = r['bbox']
        draw.rectangle([x1, y1, x2, y2], outline='red', width=2)
        txt = (r.get('text') or '')[:80]
        if font:
            draw.text((x1, max(0, y1-12)), txt, fill='red', font=font)
        else:
            draw.text((x1, max(0, y1-12)), txt, fill='red')

    if out_path:
        img.save(out_path)
        return out_path
    return img


if __name__ == '__main__':
    import argparse
    from model.model import UnifiedHTR
    from utils.option import get_args_parser

    p = argparse.ArgumentParser()
    p.add_argument('--model-weights', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--out', default='pred.png')
    args = p.parse_args()

    # minimal load: create model and load weights
    opts = get_args_parser()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = UnifiedHTR(yolo_weights=opts.yolo_weights, num_classes=opts.nb_cls, img_size=opts.img_size)
    model.load_state_dict(torch.load(args.model_weights)['model'])
    model.to(device)

    # converter creation is left to the user; here we skip decoding if not available
    res = predict_page(model, args.image, device=device, converter=None)
    visualize_page_prediction(args.image, res, out_path=args.out)
    print('Saved visualization to', args.out)
