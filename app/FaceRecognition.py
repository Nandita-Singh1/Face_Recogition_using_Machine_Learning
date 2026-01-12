# import kivy dependencies

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout

#import kivy UIX component

from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label

from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.logger import Logger

import cv2
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from layers import L1Dist
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppresses INFO and WARNING messages

import numpy as np

#building app & layout

class CamApp(App):

    def build(self):
        # Main layout components
        self.web_cam = Image(size_hint=(1, .8))
        self.button = Button(text="Verify",on_press=self.verify, size_hint=(1, .1))
        self.verification_label = Label(text="Verification Uninitiated", size_hint=(1, .1))

        # Adding items to layout
        layout = BoxLayout(orientation='vertical')
        layout.add_widget(self.web_cam)
        layout.add_widget(self.button)
        layout.add_widget(self.verification_label)

        #load tensorflow/keras model
        self.model = tf.keras.models.load_model('siamesemodel.keras', custom_objects={'L1Dist': L1Dist})


        #setup video capture device
        self.capture=cv2.VideoCapture(0)
        Clock.schedule_interval(self.update,1.0/33.0)
        return layout
    
    #Run continuuosly to get webcam feed
    def update(self,*args):
        
        #Read frame from opencv
        ret,frame=self.capture.read()
        frame=frame[120:120+250,200:200+250,:] 
        
        # flip horizontal & convert image to texture
        buf=cv2.flip(frame,0).tobytes()
        img_texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')

        img_texture.blit_buffer(buf,colorfmt='bgr',bufferfmt='ubyte')
        self.web_cam.texture=img_texture


    #load img from file & conver to 100x100px
    def preprocess(self, file_path):
        byte_img = tf.io.read_file(file_path)
        # Decode the image and convert to a tensor
        img = tf.image.decode_jpeg(byte_img)
        # Resize the image to 100x100
        img = tf.image.resize(img, (100, 100))
        # Normalize the image
        img = img / 255.0
        return img


    #bring over verification function
    def verify(self, *args):
        detection_threshold = 0.7  # Lower threshold to allow more detections
        verification_threshold = 0.5  # Keep the same for now

        # Capture input image from webcam
        SAVE_PATH = os.path.join('application_data', 'input_image', 'input_image.jpg')
        ret, frame = self.capture.read()
        if not ret:
            print("Failed to capture frame from webcam.")
            self.verification_label.text = '[color=FF0000]Failed to Capture Frame[/color]'
            self.verification_label.markup = True
            return [], False
        frame = frame[120:120 + 250, 200:200 + 250, :]
        cv2.imwrite(SAVE_PATH, frame)

        results = []
        try:
            # Load and preprocess the input image
            input_img = self.preprocess(SAVE_PATH)

            # Directory path for verification images
            verification_images_path = os.path.join('application_data', 'verification_images')

            # Check if verification images directory exists
            if not os.path.exists(verification_images_path):
                print(f"Verification images directory not found: {verification_images_path}")
                self.verification_label.text = '[color=FF0000]Verification Images Not Found[/color]'
                self.verification_label.markup = True
                return [], False

            # Iterate through validation images
            for image in os.listdir(verification_images_path):
                if image.lower().endswith(('.png', '.jpg', '.jpeg')):  # Ensure only image files are processed
                    validation_img_path = os.path.join(verification_images_path, image)
                    validation_img = self.preprocess(validation_img_path)

                    # Pass both images to the model
                    prediction = self.model.predict([input_img[None, ...], validation_img[None, ...]])
                    results.append(prediction[0][0])  # Assuming model outputs a score

            # Verification logic
            detection = np.sum(np.array(results) > detection_threshold)
            verification = detection / len(results)
            verified = verification > verification_threshold

            # Set verification text and color
            if verified:
                self.verification_label.text = '[color=00FF00]Verified[/color]'  # Green for verified
            else:
                self.verification_label.text = '[color=FF0000]Unverified[/color]'  # Red for unverified

            self.verification_label.markup = True
            return results, verified
        except Exception as e:
            import traceback
            print("Error during verification:", traceback.format_exc())
            self.verification_label.text = '[color=FF0000]Error Occurred[/color]'
            self.verification_label.markup = True
            return [], False




if __name__=='__main__':
    CamApp().run()