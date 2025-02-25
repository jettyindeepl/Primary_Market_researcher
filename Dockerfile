# Official Python image as the base
FROM python:3.10

# Set the working directory inside the container
WORKDIR /app

# Copy project files and install dependencies from requirements.txt
COPY . .
RUN pip install --no-cache-dir -r requirements.txt

# Expose Flask's default port
EXPOSE 5000

# Default command to run the Flask app
CMD ["python", "-u", "src/orchestrator.py"]
