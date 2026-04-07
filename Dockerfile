# Use the PyTorch CUDA base image
FROM pytorch/pytorch:2.4.1-cuda11.8-cudnn9-runtime

# Set the working directory
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir numpy==1.23.5 tensorflow==2.12.0 keras==2.12.0
RUN pip install --no-cache-dir -r requirements.txt
# OpenCV is a bitch, so we're trying with conda
RUN conda install opencv --yes

# Add Palantir user
RUN useradd --no-log-init -m -u 5001 ptdocker

# Switch to the new user
USER 5001

# Copy the application code
COPY models ./models
COPY main.py .

ENV API_TIMEOUT=1800

# Expose the port the app will run on
EXPOSE 8000

# Set the CMD to run the app using uvicorn
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port 8000 --timeout-keep-alive $API_TIMEOUT"]