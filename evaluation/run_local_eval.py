import os, sys, json, cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

CULANE  = os.path.join(os.path.dirname(__file__), '../data/CULane')
WEIGHTS = os.path.join(os.path.dirname(__file__), '../backend/weights')
OUT     = os.path.join(os.path.dirname(__file__), '../evaluation/results_comparison.json')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../models/erfnet'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../models/polylane'))
from erfnet   import ERFNet
from polylane import PolyLaneNet

MEAN, STD = np.array([0.485,0.456,0.406]), np.array([0.229,0.224,0.225])
H, W = 208, 576

SPLIT_FILES = {
    'normal':  'test0_normal.txt',
    'crowded': 'test1_crowd.txt',
    'hlight':  'test2_hlight.txt',
    'shadow':  'test3_shadow.txt',
    'noline':  'test4_noline.txt',
    'arrow':   'test5_arrow.txt',
    'curve':   'test6_curve.txt',
    'cross':   'test7_cross.txt',
    'night':   'test8_night.txt',
}


def preprocess(img):
    img = cv2.resize(img, (W, H)).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


class CULaneTestDataset(Dataset):
    def __init__(self, list_path):
        with open(list_path) as f:
            lines = [l.strip() for l in f if l.strip()]
        self.samples = [l for l in lines
                        if os.path.exists(os.path.join(CULANE, l))]

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        rel  = self.samples[idx]
        img  = cv2.cvtColor(cv2.imread(os.path.join(CULANE, rel)), cv2.COLOR_BGR2RGB)
        # mask
        mp   = rel.replace('.jpg', '.png')
        mask_path = os.path.join(CULANE, 'laneseg_label_w16_test', mp)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) \
               else np.zeros((590, 1640), dtype=np.uint8)
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        return preprocess(img), torch.from_numpy(mask).long()


def mask_to_lanes(mask):
    lanes = []
    for lid in range(1, 5):
        yx = np.argwhere(mask == lid)
        if len(yx) < 5: continue
        yx = yx[np.argsort(yx[:, 0])]
        lanes.append(np.stack([yx[:, 1], yx[:, 0]], axis=1))
    return lanes


def lane_f1(pred_lanes, gt_lanes, thr=50):
    if not gt_lanes and not pred_lanes: return 1., 1., 1.
    if not gt_lanes:  return 0., 1., 0.
    if not pred_lanes: return 1., 0., 0.
    matched, tp = set(), 0
    for pred in pred_lanes:
        for gi, gt in enumerate(gt_lanes):
            if gi in matched: continue
            ys = np.linspace(0, H - 1, 50)
            px = np.interp(ys, pred[:, 1], pred[:, 0], left=np.nan, right=np.nan)
            gx = np.interp(ys, gt[:, 1],  gt[:, 0],  left=np.nan, right=np.nan)
            v  = (~np.isnan(px)) & (~np.isnan(gx))
            if v.sum() > 0 and np.abs(px[v] - gx[v]).mean() < thr:
                tp += 1; matched.add(gi); break
    fp = len(pred_lanes) - tp; fn = len(gt_lanes) - tp
    pr = tp / (tp + fp) if tp + fp else 0.
    re = tp / (tp + fn) if tp + fn else 0.
    return pr, re, 2 * pr * re / (pr + re) if pr + re else 0.


def poly_pred_to_lanes(out, idx, vis_thr=0.5):
    lanes = []
    for lid in range(out['visibility'].shape[1]):
        if out['visibility'][idx, lid].item() < vis_thr: continue
        coeffs = out['coeffs'][idx, lid].cpu().numpy()
        sy = out['start_y'][idx, lid].item()
        ey = out['end_y'][idx, lid].item()
        y0, y1 = int(min(sy, ey) * H), int(max(sy, ey) * H)
        ys, xs = [], []
        for y in range(max(0, y0), min(H, y1 + 1), 2):
            x = sum(coeffs[i] * ((y / H) ** i) for i in range(len(coeffs))) * W
            if 0 <= x < W: ys.append(y); xs.append(x)
        if len(ys) >= 5:
            lanes.append(np.stack([xs, ys], axis=1))
    return lanes


def load_models(device):
    models = {}

    erf_path = os.path.join(WEIGHTS, 'erfnet.pth')
    if os.path.exists(erf_path):
        m = ERFNet(num_classes=5).to(device)
        state = torch.load(erf_path, map_location=device, weights_only=False)
        state = {k.replace("conv3x1d","conv3x1_d").replace("conv1x3d","conv1x3_d"): v
                 for k, v in state.items()}
        m.load_state_dict(state, strict=False)
        m.eval()
        models['erfnet'] = m
        print('ERFNet loaded')
    else:
        print(f'[WARN] erfnet.pth not found at {erf_path}')

    poly_path = os.path.join(WEIGHTS, 'polylane.pth')
    if os.path.exists(poly_path):
        m = PolyLaneNet().to(device)
        m.load_state_dict(torch.load(poly_path, map_location=device, weights_only=False), strict=False)
        m.eval()
        models['polylane'] = m
        print('PolyLaneNet loaded')
    else:
        print(f'[WARN] polylane.pth not found at {poly_path}')

    return models


def main():
    device = torch.device('mps' if torch.backends.mps.is_available()
                          else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    models = load_models(device)
    if not models:
        print('No models loaded — aborting')
        return

    split_dir = os.path.join(CULANE, 'list', 'test_split')
    results   = {name: {} for name in models}
    summary   = []

    for cat, fname in SPLIT_FILES.items():
        list_path = os.path.join(split_dir, fname)
        if not os.path.exists(list_path):
            print(f'[SKIP] {cat}: list file not found')
            continue

        ds = CULaneTestDataset(list_path)
        if len(ds) == 0:
            print(f'[SKIP] {cat}: 0 images found on disk')
            continue

        loader = DataLoader(ds, batch_size=8, shuffle=False,
                            num_workers=2, pin_memory=False)
        print(f'\n[{cat}] {len(ds):,} images')

        cat_f1s = {name: [] for name in models}

        with torch.no_grad():
            for imgs, masks in tqdm(loader, desc=f'  {cat}', leave=False):
                imgs  = imgs.to(device)
                masks = masks.numpy()

                if 'erfnet' in models:
                    preds = models['erfnet'](imgs).argmax(1).cpu().numpy()
                    for i in range(len(imgs)):
                        _, _, f1 = lane_f1(mask_to_lanes(preds[i]), mask_to_lanes(masks[i]))
                        cat_f1s['erfnet'].append(f1)

                if 'polylane' in models:
                    out = {k: v.cpu() for k, v in models['polylane'](imgs).items()}
                    for i in range(len(imgs)):
                        _, _, f1 = lane_f1(poly_pred_to_lanes(out, i), mask_to_lanes(masks[i]))
                        cat_f1s['polylane'].append(f1)

        row = {'cat': cat, 'n': len(ds)}
        for name, f1s in cat_f1s.items():
            mean = round(float(np.mean(f1s)), 4) if f1s else None
            results[name][cat] = mean
            row[name] = mean
            print(f'  {name}: {mean}')
        summary.append(row)

    # Weighted overall
    for name in models:
        total_v, total_w = 0.0, 0
        for row in summary:
            v = row.get(name)
            if v is not None:
                total_v += v * row['n']
                total_w += row['n']
        results[name]['overall'] = round(total_v / total_w, 4) if total_w else None

    print('\n=== RESULTS ===')
    header = f'{"Category":<12}  {"N":>6}' + ''.join(f'  {n:>10}' for n in models)
    print(header)
    print('-' * len(header))
    for row in summary:
        line = f'{row["cat"]:<12}  {row["n"]:>6,}'
        for name in models:
            v = row.get(name)
            line += f'  {str(v or "N/A"):>10}'
        print(line)
    print('-' * len(header))
    ov_line = f'{"overall":<12}  {"":>6}'
    for name in models:
        ov_line += f'  {str(results[name].get("overall","N/A")):>10}'
    print(ov_line)

    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved → {OUT}')


if __name__ == '__main__':
    main()
