import torch
from fastapi import FastAPI, HTTPException, UploadFile, File
import uvicorn
import io
import torch.nn as nn
from streamlit import audio
from torchvision import transforms
from PIL import Image
import streamlit as st

classes = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']


class FlowerClassifer(nn.Module):
    def __init__(self):
        super().__init__()

        def conv_block(in_f, out_f):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_f),
                nn.ReLU(inplace=True)
            )

        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 16),
            nn.MaxPool2d(2, 2),

            conv_block(16, 32), conv_block(32, 32),
            nn.MaxPool2d(2, 2),

            conv_block(32, 64), conv_block(64, 128),
            conv_block(128, 128), conv_block(128, 128),
            nn.MaxPool2d(2, 2),

            conv_block(128, 256), conv_block(256, 256),
            conv_block(256, 512), conv_block(512, 512),
            nn.MaxPool2d(2, 2),

            conv_block(512, 512), conv_block(512, 512),
            conv_block(512, 512), conv_block(512, 512),
            nn.MaxPool2d(2, 2),

        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 5)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x



transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FlowerClassifer
model.load_state_dict(torch.load('flower_classifier.pth').to(device))
model.to(device)
model.eval()

flower_app = FastAPI()


def flower():
    image = st.image('image', key='image_fr')

    if not image:
        st.info('Скачайте изображение')

    st.button("определить фото")

    try:


        img = Image.open(io.BytesIO(image))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)
            result = pred.argmax(dim=1).item()
        return {'class': classes[result]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



flower()































































