import math
import numpy as np
import cv2

import mlx.core as mx
import mlx.nn as nn


def _leaky_relu(x, negative_slope=0.2):
    return mx.maximum(x, x * negative_slope)


def _pixel_unshuffle(x, scale):
    n, h, w, c = x.shape
    if h % scale != 0 or w % scale != 0:
        raise ValueError("Input size must be divisible by scale for pixel unshuffle.")
    x = mx.reshape(x, (n, h // scale, scale, w // scale, scale, c))
    x = mx.transpose(x, (0, 1, 3, 2, 4, 5))
    return mx.reshape(x, (n, h // scale, w // scale, c * scale * scale))


def _upsample_nearest(x, scale):
    x = mx.repeat(x, scale, axis=1)
    return mx.repeat(x, scale, axis=2)


class ResidualDenseBlock:
    def __init__(self, num_feat=64, num_grow_ch=32):
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

    def __call__(self, x):
        x1 = _leaky_relu(self.conv1(x))
        x2 = _leaky_relu(self.conv2(mx.concatenate((x, x1), axis=-1)))
        x3 = _leaky_relu(self.conv3(mx.concatenate((x, x1, x2), axis=-1)))
        x4 = _leaky_relu(self.conv4(mx.concatenate((x, x1, x2, x3), axis=-1)))
        x5 = self.conv5(mx.concatenate((x, x1, x2, x3, x4), axis=-1))
        return x5 * 0.2 + x


class RRDB:
    def __init__(self, num_feat, num_grow_ch=32):
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def __call__(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet:
    def __init__(self, num_in_ch, num_out_ch, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = [RRDB(num_feat, num_grow_ch) for _ in range(num_block)]
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

    def __call__(self, x):
        if self.scale == 2:
            feat = _pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = _pixel_unshuffle(x, scale=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        body_feat = feat
        for block in self.body:
            body_feat = block(body_feat)
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat
        feat = _leaky_relu(self.conv_up1(_upsample_nearest(feat, scale=2)))
        feat = _leaky_relu(self.conv_up2(_upsample_nearest(feat, scale=2)))
        out = self.conv_last(_leaky_relu(self.conv_hr(feat)))
        return out


def _assign_param(obj, name, value):
    parts = name.split(".")
    for part in parts[:-1]:
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    setattr(obj, parts[-1], mx.array(value))


def load_rrdbnet_npz(model, npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        for name in data.files:
            _assign_param(model, name, data[name])


class MlxRealESRGANer:
    def __init__(self, scale, model_path, tile=0, tile_pad=10, pre_pad=0):
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None
        self.mod_pad_h = 0
        self.mod_pad_w = 0
        self.model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        load_rrdbnet_npz(self.model, model_path)

    def pre_process(self, img):
        img = mx.array(img, dtype=mx.float32)
        self.img = mx.expand_dims(img, axis=0)
        if self.pre_pad != 0:
            self.img = mx.pad(self.img, ((0, 0), (0, self.pre_pad), (0, self.pre_pad), (0, 0)), mode="reflect")
        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            _, h, w, _ = self.img.shape
            if h % self.mod_scale != 0:
                self.mod_pad_h = self.mod_scale - h % self.mod_scale
            if w % self.mod_scale != 0:
                self.mod_pad_w = self.mod_scale - w % self.mod_scale
            if self.mod_pad_h or self.mod_pad_w:
                self.img = mx.pad(
                    self.img,
                    ((0, 0), (0, self.mod_pad_h), (0, self.mod_pad_w), (0, 0)),
                    mode="reflect",
                )

    def process(self):
        self.output = self.model(self.img)

    def post_process(self):
        if self.mod_scale is not None:
            _, h, w, _ = self.output.shape
            self.output = self.output[:, : h - self.mod_pad_h * self.scale, : w - self.mod_pad_w * self.scale, :]
        if self.pre_pad != 0:
            _, h, w, _ = self.output.shape
            self.output = self.output[:, : h - self.pre_pad * self.scale, : w - self.pre_pad * self.scale, :]
        return self.output

    def _enhance_rgb(self, img_rgb):
        if self.tile_size > 0:
            output_img = self._tile_process_numpy(img_rgb)
        else:
            self.pre_process(img_rgb)
            self.process()
            output_img = self.post_process()
            mx.eval(output_img)
            output_img = np.squeeze(np.array(output_img), axis=0)
        output_img = np.clip(output_img, 0, 1)
        return output_img

    def _tile_process_numpy(self, img_rgb):
        if self.pre_pad != 0:
            img_rgb = np.pad(
                img_rgb,
                ((0, self.pre_pad), (0, self.pre_pad), (0, 0)),
                mode="reflect",
            )
        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            h, w = img_rgb.shape[0:2]
            self.mod_pad_h = (self.mod_scale - h % self.mod_scale) % self.mod_scale
            self.mod_pad_w = (self.mod_scale - w % self.mod_scale) % self.mod_scale
            if self.mod_pad_h or self.mod_pad_w:
                img_rgb = np.pad(
                    img_rgb,
                    ((0, self.mod_pad_h), (0, self.mod_pad_w), (0, 0)),
                    mode="reflect",
                )

        height, width = img_rgb.shape[0:2]
        output_height = height * self.scale
        output_width = width * self.scale
        output = np.zeros((output_height, output_width, 3), dtype=np.float32)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)

                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                input_tile = img_rgb[
                    input_start_y_pad:input_end_y_pad,
                    input_start_x_pad:input_end_x_pad,
                    :,
                ]

                input_mx = mx.array(input_tile[None, ...], dtype=mx.float32)
                output_tile = self.model(input_mx)
                mx.eval(output_tile)
                output_tile = np.array(output_tile)[0]

                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                output[
                    output_start_y:output_end_y,
                    output_start_x:output_end_x,
                    :,
                ] = output_tile[
                    output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                    :,
                ]

        if self.mod_scale is not None:
            output = output[
                0 : height * self.scale - self.mod_pad_h * self.scale,
                0 : width * self.scale - self.mod_pad_w * self.scale,
                :,
            ]
        if self.pre_pad != 0:
            output = output[
                0 : output.shape[0] - self.pre_pad * self.scale,
                0 : output.shape[1] - self.pre_pad * self.scale,
                :,
            ]
        return output

    def enhance(self, img, outscale=None, alpha_upsampler="realesrgan"):
        h_input, w_input = img.shape[0:2]
        img = img.astype(np.float32)
        if np.max(img) > 256:
            max_range = 65535
            print("\tInput is a 16-bit image")
        else:
            max_range = 255
        img = img / max_range
        if len(img.shape) == 2:
            img_mode = "L"
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img_mode = "RGBA"
            alpha = img[:, :, 3]
            img = img[:, :, 0:3]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if alpha_upsampler == "realesrgan":
                alpha = cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB)
        else:
            img_mode = "RGB"
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        output_img = self._enhance_rgb(img)
        output_img = output_img[:, :, [2, 1, 0]]
        if img_mode == "L":
            output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2GRAY)

        if img_mode == "RGBA":
            if alpha_upsampler == "realesrgan":
                output_alpha = self._enhance_rgb(alpha)
                output_alpha = cv2.cvtColor(output_alpha, cv2.COLOR_RGB2GRAY)
            else:
                h, w = alpha.shape[0:2]
                output_alpha = cv2.resize(alpha, (w * self.scale, h * self.scale), interpolation=cv2.INTER_LINEAR)

            output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2BGRA)
            output_img[:, :, 3] = output_alpha

        if max_range == 65535:
            output = (output_img * 65535.0).round().astype(np.uint16)
        else:
            output = (output_img * 255.0).round().astype(np.uint8)

        if outscale is not None and outscale != float(self.scale):
            output = cv2.resize(
                output,
                (int(w_input * outscale), int(h_input * outscale)),
                interpolation=cv2.INTER_LANCZOS4,
            )
        return output, img_mode
