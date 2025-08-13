import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import os

class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ứng dụng Xử lý Ảnh (OpenCV)")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        self.original_image = None  # NumPy array (BGR)
        self.current_image = None   # NumPy array (BGR)
        self.contrast_value = 1.0
        
        self.create_widgets()
        self.disable_buttons()
        
    def create_widgets(self):
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        title_label = tk.Label(main_frame, 
                              text="ỨNG DỤNG XỬ LÝ ẢNH (OpenCV)", 
                              font=('Arial', 24, 'bold'),
                              fg='#f39c12', 
                              bg='#2c3e50')
        title_label.pack(pady=(0, 20))

        content_frame = tk.Frame(main_frame, bg='#2c3e50')
        content_frame.pack(fill=tk.BOTH, expand=True)

        self.image_frame = tk.Frame(content_frame, bg='#34495e', relief=tk.RAISED, bd=2)
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 20))

        self.image_label = tk.Label(self.image_frame, 
                                   text="Chọn ảnh để bắt đầu xử lý",
                                   font=('Arial', 16),
                                   fg='#bdc3c7',
                                   bg='#34495e')
        self.image_label.pack(expand=True)

        control_frame = tk.Frame(content_frame, bg='#2c3e50', width=200)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y)
        control_frame.pack_propagate(False)

        button_style = {
            'font': ('Arial', 11, 'bold'),
            'bg': '#3498db',
            'fg': 'white',
            'width': 18,
            'height': 2,
            'relief': tk.RAISED,
            'bd': 2,
            'cursor': 'hand2'
        }

        self.open_btn = tk.Button(control_frame, text="Mở ảnh", command=self.open_image, **button_style)
        self.open_btn.pack(pady=5)

        self.reset_btn = tk.Button(control_frame, text="Reset ảnh", command=self.reset_image, **button_style)
        self.reset_btn.pack(pady=5)

        self.grayscale_btn = tk.Button(control_frame, text="Chuyển ảnh xám", command=self.convert_grayscale, **button_style)
        self.grayscale_btn.pack(pady=5)

        self.lam_mo_btn = tk.Button(control_frame, text="Làm mờ ảnh", command=self.lam_mo_img, **button_style)
        self.lam_mo_btn.pack(pady=5)

        contrast_frame = tk.Frame(control_frame, bg='#2c3e50')
        contrast_frame.pack(pady=5)

        contrast_label = tk.Label(contrast_frame, text="Tương phản", font=('Arial', 10, 'bold'), fg='white', bg='#2c3e50')
        contrast_label.pack()

        self.contrast_display = tk.Label(contrast_frame, text=f"{self.contrast_value:.1f}", font=('Arial', 10, 'bold'), fg='yellow', bg='#2c3e50')
        self.contrast_display.pack()

        btn_frame = tk.Frame(contrast_frame, bg='#2c3e50')
        btn_frame.pack()

        self.decrease_contrast_btn = tk.Button(btn_frame, text="-", width=5, command=self.decrease_contrast, font=('Arial', 12, 'bold'), bg='#e74c3c', fg='white')
        self.decrease_contrast_btn.pack(side=tk.LEFT, padx=5)

        self.increase_contrast_btn = tk.Button(btn_frame, text="+", width=5, command=self.increase_contrast, font=('Arial', 12, 'bold'), bg='#2ecc71', fg='white')
        self.increase_contrast_btn.pack(side=tk.LEFT, padx=5)

        self.horizontal_flip_btn = tk.Button(control_frame, text="Phản chiều ngang", command=self.flip_horizontal, **button_style)
        self.horizontal_flip_btn.pack(pady=5)

        self.vertical_flip_btn = tk.Button(control_frame, text="Phản chiều dọc", command=self.flip_vertical, **button_style)
        self.vertical_flip_btn.pack(pady=5)

        self.lam_net_anh_btn = tk.Button(control_frame, text="Làm nét ảnh", command=self.lam_net_anh, **button_style)
        self.lam_net_anh_btn.pack(pady=5)

        self.loc_nhieu_anh_btn = tk.Button(control_frame, text="Lọc nhiễu ảnh", command=self.denoise_image, **button_style)
        self.loc_nhieu_anh_btn.pack(pady=5)

        self.face_detect_btn = tk.Button(control_frame, text="Nhận diện khuôn mặt", command=self.detect_faces, **button_style)
        self.face_detect_btn.pack(pady=5)

    def disable_buttons(self):
        self.reset_btn.config(state=tk.DISABLED)
        self.grayscale_btn.config(state=tk.DISABLED)
        self.lam_mo_btn.config(state=tk.DISABLED)
        self.decrease_contrast_btn.config(state=tk.DISABLED)
        self.increase_contrast_btn.config(state=tk.DISABLED)
        self.horizontal_flip_btn.config(state=tk.DISABLED)
        self.vertical_flip_btn.config(state=tk.DISABLED)
        self.lam_net_anh_btn.config(state=tk.DISABLED)
        self.loc_nhieu_anh_btn.config(state=tk.DISABLED)
        self.face_detect_btn.config(state=tk.DISABLED)

    def enable_buttons(self):
        self.reset_btn.config(state=tk.NORMAL)
        self.grayscale_btn.config(state=tk.NORMAL)
        self.lam_mo_btn.config(state=tk.NORMAL)
        self.decrease_contrast_btn.config(state=tk.NORMAL)
        self.increase_contrast_btn.config(state=tk.NORMAL)
        self.horizontal_flip_btn.config(state=tk.NORMAL)
        self.vertical_flip_btn.config(state=tk.NORMAL)
        self.lam_net_anh_btn.config(state=tk.NORMAL)
        self.loc_nhieu_anh_btn.config(state=tk.NORMAL)
        self.face_detect_btn.config(state=tk.NORMAL)

    def open_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
        if file_path:
            self.original_image = cv2.imread(file_path)  # BGR
            self.current_image = self.original_image.copy()
            self.display_image(self.current_image)
            self.enable_buttons()
        else:
            messagebox.showwarning("Warning", "Please select an image file.")

    def display_image(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((400, 400))
        img_tk = ImageTk.PhotoImage(img_pil)
        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk

    def reset_image(self):
        self.contrast_value = 1.0
        self.current_image = self.original_image.copy()
        self.display_image(self.current_image)
        self.contrast_display.config(text=f"{self.contrast_value:.1f}")

    def convert_grayscale(self):
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        self.current_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.display_image(self.current_image)

    def lam_mo_img(self):
        self.current_image = cv2.GaussianBlur(self.current_image, (5, 5), 0)
        self.display_image(self.current_image)

    def increase_contrast(self):
        self.contrast_value += 0.1
        self.adjust_contrast()

    def decrease_contrast(self):
        self.contrast_value -= 0.1
        self.adjust_contrast()

    def adjust_contrast(self):
        img_float = self.current_image.astype(np.float32) * self.contrast_value
        img_float = np.clip(img_float, 0, 255)
        self.current_image = img_float.astype(np.uint8)
        self.display_image(self.current_image)
        self.contrast_display.config(text=f"{self.contrast_value:.1f}")

    def flip_horizontal(self):
        self.current_image = cv2.flip(self.current_image, 1)
        self.display_image(self.current_image)

    def flip_vertical(self):
        self.current_image = cv2.flip(self.current_image, 0)
        self.display_image(self.current_image)

    def lam_net_anh(self):
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        self.current_image = cv2.filter2D(self.current_image, -1, kernel)
        self.display_image(self.current_image)

    def denoise_image(self):
        self.current_image = cv2.medianBlur(self.current_image, 3)
        self.display_image(self.current_image)

    def detect_faces(self):
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10, minSize=(30, 30))
        for (x, y, w, h) in faces:
            cv2.rectangle(self.current_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        self.display_image(self.current_image)
        messagebox.showinfo("Kết quả", f"Đã phát hiện {len(faces)} khuôn mặt.")

def main():
    root = tk.Tk()
    app = ImageProcessorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
