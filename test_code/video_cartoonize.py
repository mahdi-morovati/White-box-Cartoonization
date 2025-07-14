import cv2
import numpy as np
import tensorflow as tf
import network
import guided_filter
import os

# مسیرها
MODEL_PATH = "test_code/saved_models"
VIDEO_PATH = "test_code/videos/tamdid_captain.mp4"
OUTPUT_PATH = "test_code/videos/tamdid_captain_output_cartoon.mp4"

# بررسی وجود فایل ویدیو
if not os.path.exists(VIDEO_PATH):
    print("❌ فایل ویدیویی وجود ندارد:", VIDEO_PATH)
    exit()

# ساخت پوشه خروجی اگر وجود نداشته باشد
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# آماده‌سازی مدل
input_photo = tf.compat.v1.placeholder(tf.float32, [1, None, None, 3])
network_out = network.unet_generator(input_photo)
final_out = guided_filter.guided_filter(input_photo, network_out, r=1, eps=5e-3)
all_vars = tf.compat.v1.trainable_variables()
gene_vars = [var for var in all_vars if 'generator' in var.name]
saver = tf.compat.v1.train.Saver(var_list=gene_vars)

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)
sess.run(tf.compat.v1.global_variables_initializer())
saver.restore(sess, tf.train.latest_checkpoint(MODEL_PATH))

# پیش‌پردازش هر فریم
def preprocess(image):
    h, w, _ = image.shape
    if min(h, w) > 720:
        if h > w:
            h, w = int(720 * h / w), 720
        else:
            h, w = 720, int(720 * w / h)
        image = cv2.resize(image, (w, h))
    h, w = (h // 8) * 8, (w // 8) * 8
    image = image[:h, :w, :]
    return image

# تبدیل فریم به حالت کارتونی
def cartoonize_frame(frame):
    image = preprocess(frame)
    batch_image = image.astype(np.float32) / 127.5 - 1
    batch_image = np.expand_dims(batch_image, axis=0)
    output = sess.run(final_out, feed_dict={input_photo: batch_image})
    output = (np.squeeze(output) + 1) * 127.5
    output = np.clip(output, 0, 255).astype(np.uint8)
    return output

# خواندن ویدیو
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ ویدیو باز نشد:", VIDEO_PATH)
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (orig_w, orig_h))

print("🚀 شروع تبدیل ویدیو... لطفاً صبور باشید.")

frame_index = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cartoon = cartoonize_frame(frame)
    cartoon = cv2.resize(cartoon, (orig_w, orig_h))
    out.write(cartoon)
    frame_index += 1
    if frame_index % 10 == 0:
        print(f"✅ فریم {frame_index} پردازش شد...")

cap.release()
out.release()
sess.close()

print(f"🎉 تبدیل کامل شد. خروجی ذخیره شد در: {OUTPUT_PATH}")
