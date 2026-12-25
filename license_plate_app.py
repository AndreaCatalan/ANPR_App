#!/usr/bin/env python3
"""
License Plate Detection System - Mac Executable
Shows full car image with green boxes around plate and characters
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import requests
import io
import base64
import os
from pathlib import Path
import subprocess
import time

class LicensePlateDetectorMac:
    def __init__(self, root):
        self.root = root
        self.root.title("License Plate Detection System - Executable")
        self.root.geometry("1600x1000")
        
        # Mac-style colors
        self.bg_color = '#f5f5f7'
        self.panel_color = '#ffffff'
        self.accent_color = '#007aff'
        self.success_color = '#34c759'
        
        self.root.configure(bg=self.bg_color)
        
        # Variables
        self.current_image_path = None
        self.api_url = "http://localhost:8000"
        self.datasets_folder = None
        self.image_files = []
        self.backend_process = None
        
        # Auto-start backend
        self.ensure_backend_running()
        
        # Create UI
        self.create_widgets()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def ensure_backend_running(self):
        """Check if backend is running, start it if not"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=2)
            if response.status_code == 200:
                print("✓ Backend already running")
                return True
        except:
            pass
        
        # Backend not running - start it
        print("Starting FastAPI backend...")
        
        # Show loading dialog
        loading = tk.Toplevel()
        loading.title("Starting System")
        loading.geometry("400x150")
        loading.configure(bg='#f5f5f7')
        loading.attributes('-topmost', True)
        
        tk.Label(
            loading,
            text="🚀 Starting Backend Server...",
            font=('SF Pro Display', 14, 'bold'),
            bg='#f5f5f7',
            fg='#1d1d1f'
        ).pack(pady=30)
        
        progress_label = tk.Label(
            loading,
            text="Please wait...",
            font=('SF Pro Display', 12),
            bg='#f5f5f7',
            fg='#86868b'
        )
        progress_label.pack()
        
        loading.update()
        
        try:
            # Start backend process
            self.backend_process = subprocess.Popen(
                ['python3', 'api.py'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            # Wait for backend to be ready (max 30 seconds)
            for i in range(30):
                try:
                    response = requests.get(f"{self.api_url}/health", timeout=1)
                    if response.status_code == 200:
                        print("✓ Backend started successfully!")
                        loading.destroy()
                        return True
                except:
                    pass
                
                progress_label.config(text=f"Starting... ({i+1}s)")
                loading.update()
                time.sleep(1)
            
            # Timeout
            loading.destroy()
            messagebox.showerror(
                "Backend Failed",
                "Could not start backend server.\n\n"
                "Please check if all dependencies are installed:\n"
                "pip3 install fastapi uvicorn pillow torch transformers"
            )
            return False
            
        except Exception as e:
            loading.destroy()
            messagebox.showerror("Error", f"Failed to start backend:\n{str(e)}")
            return False
    
    def create_widgets(self):
        # Top bar
        top_bar = tk.Frame(self.root, bg=self.panel_color, height=70)
        top_bar.pack(fill='x')
        
        title_label = tk.Label(
            top_bar,
            text="🚗 License Plate Detection System - VGG19 Character Recognition",
            font=('SF Pro Display', 20, 'bold'),
            bg=self.panel_color,
            fg='#1d1d1f'
        )
        title_label.pack(pady=20)
        
        # Main container
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Left panel - Dataset browser
        left_panel = tk.Frame(main_container, bg=self.panel_color, width=350)
        left_panel.pack(side='left', fill='both', padx=(0, 10))
        
        # Dataset folder selection
        folder_frame = tk.Frame(left_panel, bg=self.panel_color)
        folder_frame.pack(fill='x', padx=15, pady=15)
        
        tk.Label(
            folder_frame,
            text="📁 Dataset Folder",
            font=('SF Pro Display', 14, 'bold'),
            bg=self.panel_color,
            fg='#1d1d1f'
        ).pack(anchor='w', pady=(0, 10))
        
        select_folder_btn = tk.Button(
            folder_frame,
            text="Select Datasets Folder",
            font=('SF Pro Display', 12),
            bg=self.accent_color,
            fg='white',
            activebackground='#0051d5',
            relief='flat',
            command=self.select_datasets_folder,
            cursor='hand2',
            pady=10,
            borderwidth=0
        )
        select_folder_btn.pack(fill='x')
        
        # Image list
        list_frame = tk.Frame(left_panel, bg=self.panel_color)
        list_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))
        
        tk.Label(
            list_frame,
            text="📸 Images",
            font=('SF Pro Display', 12, 'bold'),
            bg=self.panel_color,
            fg='#1d1d1f'
        ).pack(anchor='w', pady=(0, 10))
        
        list_canvas = tk.Canvas(list_frame, bg=self.panel_color, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=list_canvas.yview)
        self.image_list_frame = tk.Frame(list_canvas, bg=self.panel_color)
        
        self.image_list_frame.bind(
            "<Configure>",
            lambda e: list_canvas.configure(scrollregion=list_canvas.bbox("all"))
        )
        
        list_canvas.create_window((0, 0), window=self.image_list_frame, anchor="nw")
        list_canvas.configure(yscrollcommand=scrollbar.set)
        
        list_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.empty_list_label = tk.Label(
            self.image_list_frame,
            text="Select a folder\nto see images",
            font=('SF Pro Display', 11),
            bg=self.panel_color,
            fg='#86868b',
            justify='center'
        )
        self.empty_list_label.pack(pady=80)
        
        # Middle panel - Visualization (Full car + green boxes)
        middle_panel = tk.Frame(main_container, bg=self.panel_color, width=700)
        middle_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        tk.Label(
            middle_panel,
            text="🎯 Detection Visualization",
            font=('SF Pro Display', 14, 'bold'),
            bg=self.panel_color,
            fg='#1d1d1f'
        ).pack(pady=15)
        
        # Visualization display
        self.viz_label = tk.Label(
            middle_panel,
            bg='#f5f5f7',
            text="Select an image and click\n'Detect License Plate'\nto see visualization",
            font=('SF Pro Display', 12),
            fg='#86868b'
        )
        self.viz_label.pack(pady=20, padx=20, fill='both', expand=True)
        
        # Detect button
        self.detect_btn = tk.Button(
            middle_panel,
            text="🔍 Detect License Plate",
            font=('SF Pro Display', 14, 'bold'),
            bg=self.success_color,
            fg='white',
            activebackground='#248a3d',
            relief='flat',
            command=self.detect_plate,
            cursor='hand2',
            pady=12,
            state='disabled',
            borderwidth=0
        )
        self.detect_btn.pack(pady=15, padx=20, fill='x')
        
        # Right panel - Detection details
        right_panel = tk.Frame(main_container, bg=self.panel_color, width=400)
        right_panel.pack(side='right', fill='both', expand=True)
        
        tk.Label(
            right_panel,
            text="📊 Detection Details",
            font=('SF Pro Display', 14, 'bold'),
            bg=self.panel_color,
            fg='#1d1d1f'
        ).pack(pady=15)
        
        # Details area
        details_canvas = tk.Canvas(right_panel, bg=self.panel_color, highlightthickness=0)
        details_scrollbar = ttk.Scrollbar(right_panel, orient="vertical", command=details_canvas.yview)
        self.details_frame = tk.Frame(details_canvas, bg=self.panel_color)
        
        self.details_frame.bind(
            "<Configure>",
            lambda e: details_canvas.configure(scrollregion=details_canvas.bbox("all"))
        )
        
        details_canvas.create_window((0, 0), window=self.details_frame, anchor="nw")
        details_canvas.configure(yscrollcommand=details_scrollbar.set)
        
        details_canvas.pack(side="left", fill="both", expand=True, padx=10)
        details_scrollbar.pack(side="right", fill="y")
        
        tk.Label(
            self.details_frame,
            text="Results will appear here\nafter detection",
            font=('SF Pro Display', 11),
            bg=self.panel_color,
            fg='#86868b',
            justify='center'
        ).pack(pady=100)
        
        # Status bar
        self.status_bar = tk.Label(
            self.root,
            text="Ready • Select a datasets folder to begin",
            font=('SF Pro Display', 10),
            bg=self.panel_color,
            fg='#86868b',
            anchor='w'
        )
        self.status_bar.pack(side='bottom', fill='x', padx=20, pady=8)
    
    def select_datasets_folder(self):
        folder_path = filedialog.askdirectory(
            title="Select your datasets folder",
            initialdir=os.path.join(os.path.dirname(__file__), 'datasets')
        )
        
        if folder_path:
            self.datasets_folder = folder_path
            self.load_images_from_folder(folder_path)
            self.status_bar.config(
                text=f"Loaded • {len(self.image_files)} images in {os.path.basename(folder_path)}"
            )
    
    def load_images_from_folder(self, folder_path):
        for widget in self.image_list_frame.winfo_children():
            widget.destroy()
        
        self.image_files = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        
        for file in Path(folder_path).rglob('*'):
            if file.suffix.lower() in image_extensions:
                self.image_files.append(str(file))
        
        if not self.image_files:
            tk.Label(
                self.image_list_frame,
                text="No images found",
                font=('SF Pro Display', 11),
                bg=self.panel_color,
                fg='#86868b'
            ).pack(pady=50)
            return
        
        for img_path in sorted(self.image_files):
            self.create_image_list_item(img_path)
    
    def create_image_list_item(self, image_path):
        item_frame = tk.Frame(
            self.image_list_frame,
            bg='#f5f5f7',
            relief='flat',
            borderwidth=1,
            highlightbackground='#e5e5e5',
            highlightthickness=1
        )
        item_frame.pack(fill='x', pady=3, padx=3)
        
        def on_click(event=None):
            self.select_image(image_path)
        
        item_frame.bind("<Button-1>", on_click)
        
        # Thumbnail
        try:
            img = Image.open(image_path)
            img.thumbnail((50, 50), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            img_label = tk.Label(item_frame, image=photo, bg='#f5f5f7', cursor='hand2')
            img_label.image = photo
            img_label.pack(side='left', padx=8, pady=4)
            img_label.bind("<Button-1>", on_click)
        except:
            pass
        
        filename = os.path.basename(image_path)
        name_label = tk.Label(
            item_frame,
            text=filename[:30] + '...' if len(filename) > 30 else filename,
            font=('SF Pro Display', 10),
            bg='#f5f5f7',
            fg='#1d1d1f',
            anchor='w',
            cursor='hand2'
        )
        name_label.pack(side='left', fill='x', expand=True, padx=8)
        name_label.bind("<Button-1>", on_click)
    
    def select_image(self, image_path):
        self.current_image_path = image_path
        self.detect_btn.config(state='normal')
        self.status_bar.config(text=f"Selected • {os.path.basename(image_path)}")
        
        # Clear previous visualization
        self.viz_label.config(image='', text=f"Ready to detect\n{os.path.basename(image_path)}")
    
    def detect_plate(self):
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please select an image first!")
            return
        
        # Clear previous details
        for widget in self.details_frame.winfo_children():
            widget.destroy()
        
        # Show loading in visualization area
        self.viz_label.config(text="⏳ Processing...", image='')
        self.root.update()
        
        self.status_bar.config(text="Processing • Detecting license plate...")
        
        try:
            with open(self.current_image_path, 'rb') as f:
                files = {'file': f}
                response = requests.post(f"{self.api_url}/detect", files=files, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                self.display_results(result)
                
                if result['num_detections'] > 0:
                    plate_text = result['detections'][0]['plate_text']
                    self.status_bar.config(text=f"Complete • Detected: {plate_text}")
                else:
                    self.status_bar.config(text="Complete • No plate detected")
            else:
                self.viz_label.config(text=f"❌ API Error: {response.status_code}", image='')
                self.status_bar.config(text="Error • Detection failed")
        
        except requests.exceptions.ConnectionError:
            self.viz_label.config(text="❌ Cannot connect to backend", image='')
            messagebox.showerror(
                "Connection Error",
                "Cannot connect to backend!\n\n"
                "Backend may have crashed. Please restart the app."
            )
            self.status_bar.config(text="Error • Backend not available")
        except Exception as e:
            self.viz_label.config(text=f"❌ Error: {str(e)}", image='')
            self.status_bar.config(text="Error • Something went wrong")
    
    def display_results(self, result):
        """Display visualization and details"""
        if result['num_detections'] == 0:
            self.viz_label.config(text="⚠️ No license plate detected", image='')
            tk.Label(
                self.details_frame,
                text="No plate found in image",
                font=('SF Pro Display', 12),
                bg=self.panel_color,
                fg='#ff9500'
            ).pack(pady=100)
            return
        
        detection = result['detections'][0]
        
        # Display visualized image (car + green boxes)
        if 'visualized_image' in result:
            try:
                viz_img_data = result['visualized_image'].split(',')[1]
                viz_img = Image.open(io.BytesIO(base64.b64decode(viz_img_data)))
                viz_img.thumbnail((650, 650), Image.Resampling.LANCZOS)
                viz_photo = ImageTk.PhotoImage(viz_img)
                
                self.viz_label.config(image=viz_photo, text='')
                self.viz_label.image = viz_photo
            except Exception as e:
                print(f"Could not display visualization: {e}")
        
        # Display details
        # Plate text (big)
        tk.Label(
            self.details_frame,
            text=detection['plate_text'],
            font=('SF Pro Display', 28, 'bold'),
            bg=self.panel_color,
            fg=self.success_color
        ).pack(pady=15)
        
        # Metrics
        metrics = [
            ("Detection", f"{detection['confidence']*100:.1f}%"),
            ("OCR Accuracy", f"{detection['ocr_confidence']*100:.1f}%"),
            ("Characters", str(detection['num_characters'])),
            ("Method", detection['ocr_method'])
        ]
        
        for label, value in metrics:
            metric_frame = tk.Frame(self.details_frame, bg='#f5f5f7')
            metric_frame.pack(fill='x', padx=15, pady=4)
            
            tk.Label(
                metric_frame,
                text=f"{label}:",
                font=('SF Pro Display', 11),
                bg='#f5f5f7',
                fg='#86868b',
                anchor='w'
            ).pack(side='left', padx=12, pady=8)
            
            tk.Label(
                metric_frame,
                text=value,
                font=('SF Pro Display', 11, 'bold'),
                bg='#f5f5f7',
                fg='#1d1d1f',
                anchor='e'
            ).pack(side='right', padx=12, pady=8)
        
        # Character breakdown
        if detection['character_details']:
            tk.Label(
                self.details_frame,
                text="Character Breakdown",
                font=('SF Pro Display', 12, 'bold'),
                bg=self.panel_color,
                fg='#1d1d1f'
            ).pack(pady=(15, 10))
            
            char_container = tk.Frame(self.details_frame, bg=self.panel_color)
            char_container.pack()
            
            for char_detail in detection['character_details']:
                char_box = tk.Frame(char_container, bg='#f5f5f7', padx=6, pady=6)
                char_box.pack(side='left', padx=3)
                
                # Character image
                if char_detail.get('image'):
                    try:
                        char_img_data = char_detail['image'].split(',')[1]
                        char_img = Image.open(io.BytesIO(base64.b64decode(char_img_data)))
                        char_img = char_img.resize((35, 35), Image.Resampling.LANCZOS)
                        char_photo = ImageTk.PhotoImage(char_img)
                        
                        char_img_label = tk.Label(char_box, image=char_photo, bg='#f5f5f7')
                        char_img_label.image = char_photo
                        char_img_label.pack()
                    except:
                        pass
                
                conf = char_detail['confidence'] * 100
                color = self.success_color if conf > 90 else ('#ff9500' if conf > 70 else '#ff3b30')
                
                tk.Label(
                    char_box,
                    text=char_detail['character'],
                    font=('SF Pro Display', 16, 'bold'),
                    bg='#f5f5f7',
                    fg=color
                ).pack()
                
                tk.Label(
                    char_box,
                    text=f"{conf:.0f}%",
                    font=('SF Pro Display', 9),
                    bg='#f5f5f7',
                    fg='#86868b'
                ).pack()
    
    def on_closing(self):
        """Handle app closing"""
        if messagebox.askokcancel("Quit", "Close the application?"):
            if self.backend_process:
                self.backend_process.terminate()
                print("Backend stopped")
            self.root.destroy()

def main():
    root = tk.Tk()
    
    try:
        root.tk.call('tk', 'scaling', 2.0)
    except:
        pass
    
    app = LicensePlateDetectorMac(root)
    root.mainloop()

if __name__ == "__main__":
    main()