import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import requests
from io import BytesIO
import time

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.25)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

def load_model(model_path='cifar10_model.pth'):
    """Load the trained model"""
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    
    model = SimpleCNN()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    classes = checkpoint['classes']
    accuracy = checkpoint.get('accuracy', 0)
    inference_time = checkpoint.get('inference_time', 0)
    
    print(f"Model loaded successfully!")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Average Inference Time: {inference_time:.2f} ms")
    
    return model, classes

def predict_image(model, image_path=None, image_url=None):
    """Predict a single image"""
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Load image
    if image_url:
        response = requests.get(image_url)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    elif image_path:
        image = Image.open(image_path).convert('RGB')
    else:
        # Use sample image from internet if none provided
        image_url = "https://storage.googleapis.com/kaggle-datasets-images/208/614/3d6e8dd93faa7f64c874a85a78195b36/dataset-card.jpg"
        response = requests.get(image_url)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    
    # Preprocess image
    image_tensor = transform(image).unsqueeze(0)
    
    # Make prediction
    with torch.no_grad():
        # Measure inference time
        start_time = time.perf_counter()
        output = model(image_tensor)
        end_time = time.perf_counter()
        
        inference_time = (end_time - start_time) * 1000  # Convert to ms
        
        _, predicted = torch.max(output.data, 1)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
    
    return predicted.item(), probabilities, inference_time, image

def main():
    # Load model
    model, classes = load_model()
    
    #"https://storage.googleapis.com/kaggle-datasets-images/208/614/3d6e8dd93faa7f64c874a85a78195b36/dataset-card.jpg",
    #https://www.cs.toronto.edu/~kriz/cifar-10-sample/airplane1.png",
    #"https://www.cs.toronto.edu/~kriz/cifar-10-sample/automobile1.png",
    

    print("\n\nUsing local image:")
    predicted_idx, probabilities, inference_time, image = predict_image(
        model, image_path=input("enter an image:\n")
    )
    print(f"Predicted class: {classes[predicted_idx]}")
    print(f"Inference time: {inference_time:.2f} ms")
    

if __name__ == '__main__':
    main()