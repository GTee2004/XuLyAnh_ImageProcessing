import os, threading, tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import numpy as np, cv2, tensorflow as tf

IMG_SIZE = (30,30)

CLASSES = {
    0: 'Giới hạn tốc độ (20km/h)', 1: 'Giới hạn tốc độ (30km/h)',
    2: 'Giới hạn tốc độ (50km/h)', 3: 'Giới hạn tốc độ (60km/h)',
    4: 'Giới hạn tốc độ (70km/h)', 5: 'Giới hạn tốc độ (80km/h)',
    6: 'Hết giới hạn tốc độ (80km/h)', 7: 'Giới hạn tốc độ (100km/h)',
    8: 'Giới hạn tốc độ (120km/h)', 9: 'Cấm vượt',
    10: 'Cấm vượt đối với xe trên 3,5 tấn', 11: 'Ưu tiên tại giao lộ',
    12: 'Đường ưu tiên', 13: 'Nhường đường', 14: 'Dừng lại',
    15: 'Cấm phương tiện', 16: 'Cấm xe > 3,5 tấn',
    17: 'Cấm đi ngược chiều', 18: 'Cảnh báo chung',
    19: 'Đường cong nguy hiểm bên trái',
    20: 'Đường cong nguy hiểm bên phải', 21: 'Đường cong kép',
    22: 'Đường gồ ghề', 23: 'Đường trơn',
    24: 'Đường hẹp bên phải', 25: 'Công trường',
    26: 'Tín hiệu giao thông', 27: 'Người đi bộ',
    28: 'Trẻ em qua đường', 29: 'Xe đạp qua đường',
    30: 'Cảnh báo băng/tuyết', 31: 'Động vật hoang dã',
    32: 'Hết giới hạn + cấm vượt', 33: 'Rẽ phải phía trước',
    34: 'Rẽ trái phía trước', 35: 'Chỉ đi thẳng',
    36: 'Đi thẳng hoặc rẽ phải', 37: 'Đi thẳng hoặc rẽ trái',
    38: 'Giữ làn bên phải', 39: 'Giữ làn bên trái',
    40: 'Vòng xuyến bắt buộc', 41: 'Hết cấm vượt',
    42: 'Hết cấm vượt xe > 3,5 tấn'
}

def load_model_safe(path='Checkpoint/traffic_classifier.h5'):
    try:
        for g in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(g, True)
    except: pass
    alt = path.replace('.h5', '.keras')
    path = path if os.path.exists(path) else alt
    if not os.path.exists(path):
        print("⚠ Không tìm thấy model!")
        return None
    print("✅ Đã tải model:", path)
    return tf.keras.models.load_model(path)

model = load_model_safe()

# ---- IMAGE PROCESSING ----
def auto_enhance(pil_img):
    img = np.array(pil_img)
    y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb))
    y = cv2.createCLAHE(2.0,(8,8)).apply(y)
    img1 = cv2.cvtColor(cv2.merge([y,cr,cb]), cv2.COLOR_YCrCb2RGB)
    img2 = cv2.bilateralFilter(img1,7,75,75)
    blur = cv2.GaussianBlur(img2,(0,0),1.2)
    sharp = cv2.addWeighted(img2,1.5,blur,-0.5,0)
    return Image.fromarray(sharp)

def adjust_brightness_contrast(img, b=0, c=1.0):
    return cv2.convertScaleAbs(img, alpha=c, beta=b)

def adjust_hsv(img, h=0, s=1.0):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[...,0] = (hsv[...,0] + h) % 180
    hsv[...,1] = np.clip(hsv[...,1]*s, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def adjust_sharpen(img, strength=0):
    if strength <= 0: return img
    bl = cv2.GaussianBlur(img,(0,0),1.0)
    return cv2.addWeighted(img,1+strength,bl,-strength,0)

def reduce_noise(img, lvl=0):
    return img if lvl <= 0 else cv2.bilateralFilter(img,7,lvl*5,lvl*5)

def apply_all_manual(pil_img, b, c, h, s, sharp, noise):
    img = np.array(pil_img)
    img = adjust_brightness_contrast(img, b, c)
    img = adjust_hsv(img, h, s)
    img = adjust_sharpen(img, sharp)
    img = reduce_noise(img, noise)
    return Image.fromarray(img)

# ---- GUI ----
root = tk.Tk()
root.title('Nhận Diện Biển Báo Giao Thông')
root.geometry('1280x720')
root.configure(bg='#dfe6e9')

state = {'path': None, 'original': None, 'processed': None}

def fit_box(img, w, h):
    iw, ih = img.size
    s = min(w/iw, h/ih)
    return img.resize((int(iw*s), int(ih*s)), Image.Resampling.LANCZOS)

def update_images():
    if state['original']:
        im1 = ImageTk.PhotoImage(fit_box(state['original'], 400, 330))
        lbl_orig.config(image=im1)
        lbl_orig.image = im1
    if state['processed']:
        im2 = ImageTk.PhotoImage(fit_box(state['processed'], 400, 330))
        lbl_proc.config(image=im2)
        lbl_proc.image = im2

# ---- HEADER ----
hdr = tk.Frame(root, bg='#2c3e50', height=55)
hdr.pack(fill='x')
hdr.pack_propagate(False)
tk.Label(
    hdr,
    text='🚦 Hệ Thống Nhận Diện Biển Báo Giao Thông',
    font=('Arial', 20, 'bold'),
    bg='#2c3e50', fg='white'
).pack(pady=12)

# ---- MAIN LAYOUT ----
main = tk.Frame(root, bg='#dfe6e9')
main.pack(fill='both', expand=True, padx=12, pady=12)

# LEFT SIDE
left = tk.Frame(main, bg='#ecf0f1')
left.pack(side='left', fill='both', expand=True, padx=(0,8))

btns = tk.Frame(left, bg='#ecf0f1')
btns.pack(fill='x', pady=(0,10))

tk.Button(btns, text='📁 Tải Ảnh', font=('Arial', 10, 'bold'),
          bg='#3498db', fg='white',
          relief='flat', padx=15, pady=8,
          cursor='hand2').pack(side='left', padx=3)

tk.Button(btns, text='🚦 Nhận Diện', font=('Arial', 10, 'bold'),
          bg='#27ae60', fg='white',
          relief='flat', padx=15, pady=8,
          cursor='hand2').pack(side='left', padx=3)

tk.Button(btns, text='💾 Lưu Ảnh', font=('Arial', 10, 'bold'),
          bg='#f39c12', fg='white',
          relief='flat', padx=15, pady=8,
          cursor='hand2').pack(side='left', padx=3)

# IMAGES FRAME
imgs = tk.Frame(left, bg='#ecf0f1')
imgs.pack(fill='both', expand=True, pady=6)

f1 = tk.Frame(imgs, bg='white', relief='solid', bd=1)
f1.pack(side='left', fill='both', expand=True, padx=(0,6))

tk.Label(f1, text='📷 Ảnh Gốc', font=('Arial', 11, 'bold'),
         bg='#34495e', fg='white', pady=6).pack(fill='x')

lbl_orig = tk.Label(f1, text='Chưa có ảnh\nNhấn "Tải Ảnh"', bg='#ecf0f1',
                    fg='#7f8c8d', font=('Arial', 10))
lbl_orig.pack(fill='both', expand=True, padx=8, pady=8)

f2 = tk.Frame(imgs, bg='white', relief='solid', bd=1)
f2.pack(side='right', fill='both', expand=True, padx=(6,0))

tk.Label(f2, text='✨ Ảnh Đã Xử Lý', font=('Arial', 11, 'bold'),
         bg='#34495e', fg='white', pady=6).pack(fill='x')

lbl_proc = tk.Label(f2, text='Chưa xử lý\nChỉnh thanh trượt', bg='#ecf0f1',
                    fg='#7f8c8d', font=('Arial', 10))
lbl_proc.pack(fill='both', expand=True, padx=8, pady=8)

# RESULT BOX
res = tk.Frame(left, bg='#27ae60', height=65, relief='solid', bd=1)
res.pack(fill='x', pady=(10,0))
res.pack_propagate(False)
lbl_res = tk.Label(res, text='Tải ảnh lên để bắt đầu nhận diện',
                   font=('Arial', 14, 'bold'),
                   bg='#27ae60', fg='white')
lbl_res.pack(expand=True)

# RIGHT PANEL
right = tk.Frame(main, bg='white', width=300, relief='solid', bd=1)
right.pack(side='right', fill='y')
right.pack_propagate(False)

tk.Frame(right, bg='#34495e', height=45).pack(fill='x')
tk.Label(right, text='🎛️ Điều Chỉnh Ảnh', font=('Arial', 12, 'bold'),
         bg='#34495e', fg='white').place(x=60, y=10)

canvas = tk.Canvas(right, bg='white', highlightthickness=0)
scroll = ttk.Scrollbar(right, orient='vertical', command=canvas.yview)
sf = tk.Frame(canvas, bg='white')
sf.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
canvas.create_window((0,0), window=sf, anchor='nw', width=280)
canvas.configure(yscrollcommand=scroll.set)

sliders = {}

def mk_slider(p, lbl, ico, fr, to, df, res=1):
    f = tk.Frame(p, bg='white', pady=4)
    f.pack(fill='x', padx=12, pady=2)
    hd = tk.Frame(f, bg='white')
    hd.pack(fill='x')
    tk.Label(hd, text=f"{ico} {lbl}", font=('Arial', 9, 'bold'),
             bg='white', fg='#2c3e50').pack(side='left')
    vl = tk.Label(hd, text=str(df), font=('Arial', 9),
                  bg='white', fg='#e74c3c', width=6)
    vl.pack(side='right')
    sl = tk.Scale(f, from_=fr, to=to, resolution=res, orient='horizontal',
                  bg='white', fg='#2c3e50', highlightthickness=0,
                  troughcolor='#bdc3c7', activebackground='#3498db',
                  sliderlength=20, width=12, showvalue=0, length=250)
    sl.set(df)
    sl.pack(fill='x', pady=(3,0))
    sl.config(command=lambda v: vl.config(text=f"{float(v):.1f}" if res<1 else str(int(float(v)))))
    return sl

# Sliders
sliders['brightness'] = mk_slider(sf, "Độ Sáng", "☀️", -100, 100, 0)
sliders['contrast'] = mk_slider(sf, "Độ Tương Phản", "◐", 0.5, 3.0, 1.0, 0.1)
sliders['hue'] = mk_slider(sf, "Sắc Màu", "🎨", -90, 90, 0)
sliders['saturation'] = mk_slider(sf, "Độ Bão Hòa", "💧", 0.5, 2.0, 1.0, 0.1)
sliders['sharpen'] = mk_slider(sf, "Độ Sắc Nét", "🔍", 0, 2.0, 0, 0.1)
sliders['noise'] = mk_slider(sf, "Giảm Nhiễu", "🌫️", 0, 20, 0)

tk.Frame(sf, height=1, bg='#bdc3c7').pack(fill='x', padx=12, pady=8)

def mk_btn(p, txt, col):
    return tk.Button(p, text=txt, font=('Arial', 10, 'bold'), bg=col,
                     fg='white', relief='flat', padx=12, pady=10, cursor='hand2')

btn_apply = mk_btn(sf, '✨ Áp Dụng Điều Chỉnh', '#9b59b6')
btn_apply.pack(fill='x', padx=12, pady=3)

btn_auto = mk_btn(sf, '🪄 Tự Động Tăng Cường', '#16a085')
btn_auto.pack(fill='x', padx=12, pady=3)

btn_reset = mk_btn(sf, '🔄 Đặt Lại Tất Cả', '#95a5a6')
btn_reset.pack(fill='x', padx=12, pady=3)

btn_cmp = mk_btn(sf, '⚖️ So Sánh Ảnh Gốc', '#e67e22')
btn_cmp.pack(fill='x', padx=12, pady=3)

canvas.pack(side='left', fill='both', expand=True)
scroll.pack(side='right', fill='y')

# ---- FUNCTIONS ----
def upload():
    f = filedialog.askopenfilename(
        title='Chọn ảnh biển báo',
        filetypes=[('Ảnh', '*.jpg *.jpeg *.png *.bmp')]
    )
    if not f: return
    state['path'] = f
    state['original'] = Image.open(f).convert('RGB')
    state['processed'] = state['original'].copy()
    update_images()
    lbl_res.config(text='✓ Đã tải ảnh - Sẵn sàng nhận diện', bg='#27ae60')

def apply():
    if not state['original']:
        messagebox.showwarning('Cảnh báo', 'Vui lòng tải ảnh trước!')
        return
    state['processed'] = apply_all_manual(
        state['original'],
        sliders['brightness'].get(),
        sliders['contrast'].get(),
        sliders['hue'].get(),
        sliders['saturation'].get(),
        sliders['sharpen'].get(),
        sliders['noise'].get()
    )
    update_images()
    lbl_res.config(text='✓ Đã áp dụng điều chỉnh', bg='#27ae60')

def enhance():
    if not state['original']:
        messagebox.showwarning('Cảnh báo', 'Vui lòng tải ảnh trước!')
        return
    state['processed'] = auto_enhance(state['original'])
    update_images()
    lbl_res.config(text='✓ Đã tự động tăng cường', bg='#27ae60')

def reset():
    for k in ['brightness', 'hue']: sliders[k].set(0)
    for k in ['contrast', 'saturation']: sliders[k].set(1.0)
    for k in ['sharpen', 'noise']: sliders[k].set(0)
    if state['original']:
        state['processed'] = state['original'].copy()
        update_images()
    lbl_res.config(text='✓ Đã đặt lại', bg='#27ae60')

def compare():
    if not state['original'] or not state['processed']:
        messagebox.showwarning('Cảnh báo', 'Cần có cả ảnh gốc và ảnh đã xử lý!')
        return
    
    orig_arr = np.array(state['original'])
    proc_arr = np.array(state['processed'])
    if orig_arr.shape != proc_arr.shape:
        proc_arr = cv2.resize(proc_arr, (orig_arr.shape[1], orig_arr.shape[0]))
    
    diff = np.abs(orig_arr.astype(np.float32) - proc_arr.astype(np.float32))
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)
    total_pixels = orig_arr.size
    changed_pixels = np.count_nonzero(diff > 5)
    change_percent = (changed_pixels / total_pixels) * 100
    
    info = f"⚖️ So sánh | TB: {mean_diff:.2f} | Max: {max_diff:.0f} | Thay đổi: {change_percent:.1f}%"
    lbl_res.config(text=info, bg='#e67e22')

def classify():
    if not state['path']:
        messagebox.showwarning('Cảnh báo', 'Vui lòng tải ảnh trước!')
        return
    def run():
        try:
            arr = np.array(state['processed'])
            x = cv2.resize(arr, IMG_SIZE).astype(np.float32) / 255.0
            x = x[None, ...]
            if model:
                p = model.predict(x, verbose=0)[0]
                cls = int(np.argmax(p))
                conf = p[cls] * 100
                lbl_res.config(
                    text=f"🚦 {CLASSES[cls]} ({conf:.1f}%)",
                    fg='white',
                    bg='#e74c3c' if conf < 50 else '#f39c12' if conf < 75 else '#27ae60'
                )
            else:
                lbl_res.config(text='⚠ Chưa tải model', bg='#e74c3c')
        except Exception as e:
            lbl_res.config(text=f'❌ Lỗi: {e}', bg='#e74c3c')
    threading.Thread(target=run, daemon=True).start()

def save():
    if not state['processed']:
        messagebox.showwarning('Cảnh báo', 'Không có ảnh để lưu!')
        return
    f = filedialog.asksaveasfilename(
        defaultextension='.png',
        filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg')]
    )
    if f:
        state['processed'].save(f)
        messagebox.showinfo('Thành công', 'Đã lưu ảnh!')

# ---- ASSIGN BUTTONS ----
btns.winfo_children()[0].config(command=upload)
btns.winfo_children()[1].config(command=classify)
btns.winfo_children()[2].config(command=save)

btn_apply.config(command=apply)
btn_auto.config(command=enhance)
btn_reset.config(command=reset)
btn_cmp.config(command=compare)

root.mainloop()
