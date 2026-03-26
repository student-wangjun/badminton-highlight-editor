"""
Simplified TrackNet inference pipeline.
Extracted from github.com/qaz812345/TrackNetV3 (predict.py, test.py, dataset.py)

Provides a single function: run_tracknet_inference(video_path, ...) -> dict
that returns per-frame ball coordinates without needing the full TrackNetV3 repo.
"""

import math
import cv2
import numpy as np
from PIL import Image

import torch
from torch.utils.data import IterableDataset, DataLoader

from .model import TrackNet, InpaintNet

# TrackNet constants
HEIGHT = 288
WIDTH = 512
DELTA_T = 1 / math.sqrt(HEIGHT**2 + WIDTH**2)
COOR_TH = DELTA_T * 50


def get_device():
    """Select best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_tracknet(checkpoint_path, device=None):
    """Load TrackNet model from checkpoint.

    Returns:
        model, seq_len, bg_mode
    """
    if device is None:
        device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    seq_len = ckpt['param_dict']['seq_len']
    bg_mode = ckpt['param_dict']['bg_mode']

    # Determine input channels
    if bg_mode == 'subtract':
        in_dim = seq_len
    elif bg_mode == 'subtract_concat':
        in_dim = seq_len * 4
    elif bg_mode == 'concat':
        in_dim = (seq_len + 1) * 3
    else:
        in_dim = seq_len * 3

    model = TrackNet(in_dim=in_dim, out_dim=seq_len)
    model.load_state_dict(ckpt['model'])
    model = model.to(device)
    model.eval()
    return model, seq_len, bg_mode


def load_inpaintnet(checkpoint_path, device=None):
    """Load InpaintNet model from checkpoint.

    Returns:
        model, seq_len
    """
    if device is None:
        device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    seq_len = ckpt['param_dict']['seq_len']

    model = InpaintNet()
    model.load_state_dict(ckpt['model'])
    model = model.to(device)
    model.eval()
    return model, seq_len


# ---------------------------------------------------------------------------
# Heatmap -> coordinates
# ---------------------------------------------------------------------------

def predict_location(heatmap):
    """Get (x, y, w, h) bounding box from a binary heatmap."""
    if np.amax(heatmap) == 0:
        return 0, 0, 0, 0
    (cnts, _) = cv2.findContours(heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(ctr) for ctr in cnts]
    max_area_idx = 0
    max_area = rects[0][2] * rects[0][3]
    for i in range(1, len(rects)):
        area = rects[i][2] * rects[i][3]
        if area > max_area:
            max_area_idx = i
            max_area = area
    return rects[max_area_idx]


def get_ensemble_weight(seq_len, mode='weight'):
    """Positional weight for temporal ensemble."""
    if mode == 'average':
        return torch.ones(seq_len) / seq_len
    weight = torch.ones(seq_len)
    for i in range(math.ceil(seq_len / 2)):
        weight[i] = i + 1
        weight[seq_len - i - 1] = i + 1
    return weight / weight.sum()


def generate_inpaint_mask(pred_dict, th_h):
    """Generate inpaint mask for InpaintNet from TrackNet predictions."""
    y = np.array(pred_dict['Y'])
    vis_pred = np.array(pred_dict['Visibility'])
    inpaint_mask = np.zeros_like(y)
    i = 0
    j = 0
    while j < len(vis_pred):
        while i < len(vis_pred) - 1 and vis_pred[i] == 1:
            i += 1
        j = i
        while j < len(vis_pred) - 1 and vis_pred[j] == 0:
            j += 1
        if j == i:
            break
        elif i == 0 and y[j] > th_h:
            inpaint_mask[:j] = 1
        elif (i > 1 and y[i - 1] > th_h) and (j < len(vis_pred) and y[j] > th_h):
            inpaint_mask[i:j] = 1
        i = j
    return inpaint_mask.tolist()


# ---------------------------------------------------------------------------
# Streaming video dataset (for large videos)
# ---------------------------------------------------------------------------

class _VideoIterableDataset(IterableDataset):
    """Streams video frames in sliding windows for TrackNet inference."""

    def __init__(self, video_file, seq_len=8, sliding_step=1, bg_mode='',
                 max_sample_num=1800, video_range=None, frame_range=None):
        self.video_file = video_file
        self.seq_len = seq_len
        self.sliding_step = sliding_step
        self.bg_mode = bg_mode
        self.frame_range = frame_range  # (start_frame, end_frame) or None

        cap = cv2.VideoCapture(video_file)
        self.video_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = int(cap.get(cv2.CAP_PROP_FPS))
        self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Effective range for iteration
        if frame_range is not None:
            self.iter_start = max(0, frame_range[0])
            self.iter_end = min(self.video_len, frame_range[1])
            self.effective_len = self.iter_end - self.iter_start
        else:
            self.iter_start = 0
            self.iter_end = self.video_len
            self.effective_len = self.video_len

        if bg_mode:
            # Use frame_range for median if no video_range specified
            if video_range is None and frame_range is not None:
                video_range = (frame_range[0] / max(1, self.fps),
                               frame_range[1] / max(1, self.fps))
            self.median = self._gen_median(max_sample_num, video_range)
        else:
            self.median = None

    def _gen_median(self, max_sample_num, video_range):
        cap = cv2.VideoCapture(self.video_file)
        if video_range is None:
            start_frame, end_frame = 0, self.video_len
        else:
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            start_frame = max(0, video_range[0] * fps)
            end_frame = min(video_range[1] * fps, self.video_len)
        seg_len = end_frame - start_frame
        sample_step = max(1, seg_len // max_sample_num)

        frames = []
        for i in range(start_frame, end_frame, sample_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            success, frame = cap.read()
            if not success:
                break
            frames.append(frame)
        cap.release()
        median = np.median(frames, 0)[..., ::-1]  # BGR -> RGB
        if self.bg_mode == 'concat':
            median = Image.fromarray(median.astype('uint8'))
            median = np.array(median.resize(size=(WIDTH, HEIGHT)))
            median = np.moveaxis(median, -1, 0)
        return median

    def _process_frames(self, imgs):
        """Process RGB frame sequence into model input tensor."""
        frames = np.array([]).reshape(0, HEIGHT, WIDTH)
        for i in range(self.seq_len):
            img = Image.fromarray(imgs[i])
            if self.bg_mode == 'subtract':
                img = Image.fromarray(
                    np.sum(np.absolute(img - self.median), 2).astype('uint8'))
                img = np.array(img.resize(size=(WIDTH, HEIGHT)))
                img = img.reshape(1, HEIGHT, WIDTH)
            elif self.bg_mode == 'subtract_concat':
                diff_img = Image.fromarray(
                    np.sum(np.absolute(img - self.median), 2).astype('uint8'))
                diff_img = np.array(diff_img.resize(size=(WIDTH, HEIGHT)))
                diff_img = diff_img.reshape(1, HEIGHT, WIDTH)
                img = np.array(img.resize(size=(WIDTH, HEIGHT)))
                img = np.moveaxis(img, -1, 0)
                img = np.concatenate((img, diff_img), axis=0)
            else:
                img = np.array(img.resize(size=(WIDTH, HEIGHT)))
                img = np.moveaxis(img, -1, 0)
            frames = np.concatenate((frames, img), axis=0)
        if self.bg_mode == 'concat':
            frames = np.concatenate((self.median, frames), axis=0)
        frames /= 255.0
        return frames

    def __iter__(self):
        cap = cv2.VideoCapture(self.video_file)
        start_frame = self.iter_start
        end_frame = self.iter_end

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        success = True
        start_f_id, end_f_id = start_frame, start_frame
        frame_list = []
        while success and end_f_id < end_frame:
            while len(frame_list) < self.seq_len:
                if end_f_id >= end_frame:
                    break
                success, frame = cap.read()
                if not success:
                    break
                frame_list.append(frame)
                end_f_id += 1

            if not frame_list:
                break

            data_idx = [(0, i) for i in range(start_f_id, end_f_id)]
            if len(data_idx) < self.seq_len:
                data_idx.extend([(0, end_f_id - 1)] * (self.seq_len - len(data_idx)))
                frame_list.extend([frame_list[-1]] * (self.seq_len - len(frame_list)))
            data_idx = np.array(data_idx)
            rgb_frames = np.array(frame_list)[..., ::-1]  # BGR -> RGB
            frames = self._process_frames(rgb_frames)
            yield data_idx, frames

            frame_list = frame_list[self.sliding_step:]
            start_f_id += self.sliding_step
        cap.release()


# ---------------------------------------------------------------------------
# Coordinate prediction from heatmaps or inpainted coordinates
# ---------------------------------------------------------------------------

def _predict_from_output(indices, y_pred=None, c_pred=None, img_scaler=(1, 1)):
    """Convert model output to per-frame coordinate dict."""
    pred_dict = {'Frame': [], 'X': [], 'Y': [], 'Visibility': []}
    batch_size, seq_len = indices.shape[0], indices.shape[1]
    indices = indices.detach().cpu().numpy() if torch.is_tensor(indices) else (
        indices.numpy() if hasattr(indices, 'numpy') else np.array(indices))

    if y_pred is not None:
        y_pred = y_pred > 0.5
        y_pred = y_pred.detach().cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        # to_img_format: convert (N, L, H, W) from float to uint8
        y_pred = (y_pred * 255).astype('uint8')

    if c_pred is not None:
        c_pred = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

    prev_f_i = -1
    for n in range(batch_size):
        for f in range(seq_len):
            f_i = indices[n][f][1]
            if f_i != prev_f_i:
                if c_pred is not None:
                    c_p = c_pred[n][f]
                    cx_pred = int(c_p[0] * WIDTH * img_scaler[0])
                    cy_pred = int(c_p[1] * HEIGHT * img_scaler[1])
                elif y_pred is not None:
                    y_p = y_pred[n][f]
                    bbox = predict_location(y_p)
                    cx_pred = int(bbox[0] + bbox[2] / 2)
                    cy_pred = int(bbox[1] + bbox[3] / 2)
                    cx_pred = int(cx_pred * img_scaler[0])
                    cy_pred = int(cy_pred * img_scaler[1])
                else:
                    raise ValueError('Need y_pred or c_pred')
                vis_pred = 0 if cx_pred == 0 and cy_pred == 0 else 1
                pred_dict['Frame'].append(int(f_i))
                pred_dict['X'].append(cx_pred)
                pred_dict['Y'].append(cy_pred)
                pred_dict['Visibility'].append(vis_pred)
                prev_f_i = f_i
            else:
                break
    return pred_dict


# ---------------------------------------------------------------------------
# Main inference function
# ---------------------------------------------------------------------------

def run_tracknet_inference(video_path, tracknet_path, inpaintnet_path=None,
                           batch_size=8, eval_mode='weight',
                           max_sample_num=1800, video_range=None,
                           frame_range=None, progress_callback=None):
    """Run TrackNet (+ optional InpaintNet) inference on a video.

    Args:
        video_path: Path to input video file.
        tracknet_path: Path to TrackNet checkpoint (.pt).
        inpaintnet_path: Path to InpaintNet checkpoint (.pt), or None.
        batch_size: Batch size for inference.
        eval_mode: 'weight' (temporal ensemble) or 'nonoverlap'.
        max_sample_num: Max frames sampled for median image generation.
        video_range: Optional (start_sec, end_sec) for median generation.
        frame_range: Optional (start_frame, end_frame) to process only a sub-range.
        progress_callback: Optional callable(current, total, message).

    Returns:
        pred_dict: {'Frame': [...], 'X': [...], 'Y': [...], 'Visibility': [...]}
        metadata: {'fps': int, 'width': int, 'height': int, 'total_frames': int}
    """
    device = get_device()

    # Load TrackNet
    tracknet, seq_len, bg_mode = load_tracknet(tracknet_path, device)

    # Video info
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    w_scaler, h_scaler = w / WIDTH, h / HEIGHT
    img_scaler = (w_scaler, h_scaler)

    tracknet_pred_dict = {
        'Frame': [], 'X': [], 'Y': [], 'Visibility': [], 'Inpaint_Mask': [],
        'Img_scaler': (w_scaler, h_scaler), 'Img_shape': (w, h)
    }

    if progress_callback:
        progress_callback(0, 100, 'Running TrackNet inference...')

    # Use temporal ensemble (sliding_step=1)
    sliding_step = 1 if eval_mode != 'nonoverlap' else seq_len

    dataset = _VideoIterableDataset(
        video_path, seq_len=seq_len, sliding_step=sliding_step,
        bg_mode=bg_mode, max_sample_num=max_sample_num, video_range=video_range,
        frame_range=frame_range
    )
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    video_len = dataset.effective_len

    if eval_mode == 'nonoverlap':
        # Simple non-overlap mode
        num_sequences = math.ceil(video_len / seq_len)
        total_batches = math.ceil(num_sequences / batch_size)
        for step, (i, x) in enumerate(data_loader):
            x = x.float().to(device)
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()
            tmp_pred = _predict_from_output(i, y_pred=y_pred, img_scaler=img_scaler)
            for key in tmp_pred:
                tracknet_pred_dict[key].extend(tmp_pred[key])
            if progress_callback:
                pct = min(70, int(70 * (step + 1) / max(1, total_batches)))
                progress_callback(pct, 100, f'TrackNet: batch {step + 1}/{total_batches}')
    else:
        # Temporal ensemble mode
        num_sample = video_len - seq_len + 1
        sample_count = 0
        buffer_size = seq_len - 1
        batch_i = torch.arange(seq_len)
        frame_i = torch.arange(seq_len - 1, -1, -1)
        y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
        weight = get_ensemble_weight(seq_len, eval_mode)
        total_steps = math.ceil(num_sample / batch_size)
        for step, (i, x) in enumerate(data_loader):
            x = x.float().to(device)
            b_size = i.shape[0]
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()

            y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
            ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
            ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

            for b in range(b_size):
                if sample_count < buffer_size:
                    y_p = y_pred_buffer[batch_i + b, frame_i].sum(0) / (sample_count + 1)
                else:
                    y_p = (y_pred_buffer[batch_i + b, frame_i] * weight[:, None, None]).sum(0)

                ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
                ensemble_y_pred = torch.cat((ensemble_y_pred, y_p.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
                sample_count += 1

                if sample_count == num_sample:
                    y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                    y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)
                    for f_idx in range(1, seq_len):
                        y_p = y_pred_buffer[batch_i + b + f_idx, frame_i].sum(0) / (seq_len - f_idx)
                        ensemble_i = torch.cat((ensemble_i, i[-1][f_idx].reshape(1, 1, 2)), dim=0)
                        ensemble_y_pred = torch.cat((ensemble_y_pred, y_p.reshape(1, 1, HEIGHT, WIDTH)), dim=0)

            tmp_pred = _predict_from_output(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
            for key in tmp_pred:
                tracknet_pred_dict[key].extend(tmp_pred[key])

            y_pred_buffer = y_pred_buffer[-buffer_size:]

            if progress_callback:
                pct = min(70, int(70 * (step + 1) / max(1, total_steps)))
                progress_callback(pct, 100, f'TrackNet: batch {step + 1}/{total_steps}')

    # Run InpaintNet if provided
    if inpaintnet_path:
        if progress_callback:
            progress_callback(70, 100, 'Running InpaintNet...')

        inpaintnet, inp_seq_len = load_inpaintnet(inpaintnet_path, device)
        tracknet_pred_dict['Inpaint_Mask'] = generate_inpaint_mask(
            tracknet_pred_dict, th_h=h * 0.05)

        inpaint_pred_dict = {'Frame': [], 'X': [], 'Y': [], 'Visibility': []}

        # Build coordinate sequences for InpaintNet
        x_pred = tracknet_pred_dict['X']
        y_pred = tracknet_pred_dict['Y']
        vis_pred = tracknet_pred_dict['Visibility']
        inpaint_mask = tracknet_pred_dict['Inpaint_Mask']
        n_frames = len(x_pred)

        # Sliding window over coordinates
        inp_sliding = 1 if eval_mode != 'nonoverlap' else inp_seq_len
        sequences = []
        seq_indices = []
        for start in range(0, n_frames, inp_sliding):
            seq_coor = []
            seq_mask = []
            seq_idx = []
            for f in range(inp_seq_len):
                idx = min(start + f, n_frames - 1)
                seq_coor.append([x_pred[idx] / w, y_pred[idx] / h])
                seq_mask.append([inpaint_mask[idx]])
                seq_idx.append([0, idx])
            sequences.append((np.array(seq_idx), np.array(seq_coor, dtype=np.float32),
                              np.array(seq_mask, dtype=np.float32)))
            if start + inp_seq_len >= n_frames:
                break

        if eval_mode == 'nonoverlap':
            # Simple pass
            for si in range(0, len(sequences), batch_size):
                batch = sequences[si:si + batch_size]
                b_idx = np.stack([s[0] for s in batch])
                b_coor = torch.tensor(np.stack([s[1] for s in batch]))
                b_mask = torch.tensor(np.stack([s[2] for s in batch]))

                with torch.no_grad():
                    c_inpaint = inpaintnet(b_coor.to(device), b_mask.to(device)).detach().cpu()
                    c_inpaint = c_inpaint * b_mask + b_coor * (1 - b_mask)

                th_mask = (c_inpaint[:, :, 0] < COOR_TH) & (c_inpaint[:, :, 1] < COOR_TH)
                c_inpaint[th_mask] = 0.0

                tmp_pred = _predict_from_output(
                    torch.tensor(b_idx), c_pred=c_inpaint, img_scaler=img_scaler)
                for key in tmp_pred:
                    inpaint_pred_dict[key].extend(tmp_pred[key])
        else:
            # Temporal ensemble for InpaintNet
            num_inp_sample = len(sequences)
            sample_count = 0
            buffer_size = inp_seq_len - 1
            batch_i_inp = torch.arange(inp_seq_len)
            frame_i_inp = torch.arange(inp_seq_len - 1, -1, -1)
            coor_buffer = torch.zeros((buffer_size, inp_seq_len, 2), dtype=torch.float32)
            weight_inp = get_ensemble_weight(inp_seq_len, eval_mode)

            for si in range(0, len(sequences), batch_size):
                batch = sequences[si:si + batch_size]
                b_idx = np.stack([s[0] for s in batch])
                b_coor = torch.tensor(np.stack([s[1] for s in batch]))
                b_mask = torch.tensor(np.stack([s[2] for s in batch]))
                b_size = len(batch)

                with torch.no_grad():
                    c_inpaint = inpaintnet(b_coor.to(device), b_mask.to(device)).detach().cpu()
                    c_inpaint = c_inpaint * b_mask + b_coor * (1 - b_mask)

                th_mask = (c_inpaint[:, :, 0] < COOR_TH) & (c_inpaint[:, :, 1] < COOR_TH)
                c_inpaint[th_mask] = 0.0

                coor_buffer = torch.cat((coor_buffer, c_inpaint), dim=0)
                ensemble_i_inp = torch.empty((0, 1, 2), dtype=torch.float32)
                ensemble_c = torch.empty((0, 1, 2), dtype=torch.float32)

                for b in range(b_size):
                    if sample_count < buffer_size:
                        c = coor_buffer[batch_i_inp + b, frame_i_inp].sum(0) / (sample_count + 1)
                    else:
                        c = (coor_buffer[batch_i_inp + b, frame_i_inp] * weight_inp[:, None]).sum(0)

                    ensemble_i_inp = torch.cat(
                        (ensemble_i_inp, torch.tensor(b_idx[b][0]).reshape(1, 1, 2).float()), dim=0)
                    ensemble_c = torch.cat((ensemble_c, c.reshape(1, 1, 2)), dim=0)
                    sample_count += 1

                    if sample_count == num_inp_sample:
                        coor_zero_pad = torch.zeros((buffer_size, inp_seq_len, 2), dtype=torch.float32)
                        coor_buffer = torch.cat((coor_buffer, coor_zero_pad), dim=0)
                        for f_idx in range(1, inp_seq_len):
                            c = coor_buffer[batch_i_inp + b + f_idx, frame_i_inp].sum(0) / (inp_seq_len - f_idx)
                            ensemble_i_inp = torch.cat(
                                (ensemble_i_inp, torch.tensor(b_idx[-1][f_idx]).reshape(1, 1, 2).float()), dim=0)
                            ensemble_c = torch.cat((ensemble_c, c.reshape(1, 1, 2)), dim=0)

                th_mask2 = (ensemble_c[:, :, 0] < COOR_TH) & (ensemble_c[:, :, 1] < COOR_TH)
                ensemble_c[th_mask2] = 0.0

                tmp_pred = _predict_from_output(ensemble_i_inp, c_pred=ensemble_c, img_scaler=img_scaler)
                for key in tmp_pred:
                    inpaint_pred_dict[key].extend(tmp_pred[key])

                coor_buffer = coor_buffer[-buffer_size:]

        pred_dict = inpaint_pred_dict
        if progress_callback:
            progress_callback(90, 100, 'InpaintNet complete')
    else:
        pred_dict = tracknet_pred_dict

    if progress_callback:
        progress_callback(100, 100, 'Inference complete')

    # Remove internal keys
    output = {
        'Frame': pred_dict['Frame'],
        'X': pred_dict['X'],
        'Y': pred_dict['Y'],
        'Visibility': pred_dict['Visibility'],
    }
    metadata = {
        'fps': fps,
        'width': w,
        'height': h,
        'total_frames': total_frames,
    }
    return output, metadata
