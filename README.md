# Invoice Extractor API

A robust API service for extracting structured data from invoice documents (PDF and images) using the Qwen2-VL-2B-Instruct vision model. The service processes invoices and returns the extracted information in a structured JSON format.

## Features

- **Multi-format Support**: Process both PDF and image invoices (JPG, PNG)
- **RESTful API**: Simple HTTP endpoints for easy integration
- **API Key Authentication**: Secure access control with API keys
- **Batch Processing**: Process multiple pages from PDF documents
- **Data Validation**: Built-in validation for extracted invoice data
- **Cross-platform**: Works on Windows, macOS, and Linux

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- Poppler (for PDF processing)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd invoice_extractor
   ```

2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   
   If `requirements.txt` doesn't exist, install the core dependencies:
   ```bash
   pip install torch flask transformers pdf2image pillow
   ```

3. **Poppler Setup (Required for PDF processing)**

   - **Windows**:
     1. Download poppler from: https://github.com/oschwartz10612/poppler-windows/releases/
     2. Extract to a known location (e.g., `C:\poppler`)
     3. Add the `bin` directory to your system PATH or specify the path in the configuration

   - **macOS**:
     ```bash
     brew install poppler
     ```

   - **Linux (Debian/Ubuntu)**:
     ```bash
     sudo apt-get install poppler-utils
     ```

## Configuration

1. Set up environment variables in a `.env` file:
   ```
   ADMIN_KEY=your_secure_admin_key
   ```

2. Update the `POPPLER_PATH` in `api_server.py` if you installed Poppler in a non-standard location.

## Usage

### Starting the API Server

```bash
python api_server.py
```

The server will start on `http://0.0.0.0:5000` by default.

### API Endpoints

#### 1. Extract Invoice Data

**Endpoint:** `POST /extract`

**Headers:**
```
Content-Type: multipart/form-data
X-API-Key: your_api_key
```

**Parameters:**
- `file`: (required) The invoice file to process (PDF, JPG, or PNG)

**Example using cURL:**
```bash
curl -X POST 'http://localhost:5000/extract' \
  -H 'X-API-Key: your_api_key' \
  -F 'file=@/path/to/your/invoice.pdf'
```

#### 2. Generate New API Key (Admin Only)

**Endpoint:** `POST /generate_key`

**Headers:**
```
X-Admin-Key: your_admin_key
```

**Example using cURL:**
```bash
curl -X POST 'http://localhost:5000/generate_key' \
  -H 'X-Admin-Key: your_admin_key'
```

### Response Format

Successful responses will be in JSON format with the following structure:

```json
{
  "success": true,
  "data": {
    "vendor_name": "Vendor Name",
    "invoice_number": "INV-12345",
    "invoice_date": "2025-01-20",
    "total_amount": 123.45,
    "items": [
      {
        "description": "Product 1",
        "quantity": 1,
        "unit_price": 100.00,
        "total": 100.00
      }
    ]
  },
  "metadata": {
    "processing_time": 2.34,
    "pages_processed": 1
  }
}
```

## Project Structure

```
invoice_extractor/
├── api_server.py        # Main FastAPI application
├── invoice_processor.py # Core invoice processing logic
├── poppler/            # Poppler binaries (Windows)
├── uploads/            # Temporary storage for uploaded files
├── output/             # Directory for processed outputs
└── api_keys.txt        # Stores generated API keys
```

## Security Considerations

1. **API Keys**: 
   - Always use HTTPS in production
   - Rotate API keys regularly
   - Keep the admin key secure

2. **File Uploads**:
   - Files are scanned for validity before processing
   - Temporary files are automatically cleaned up

## Troubleshooting

1. **Poppler not found**
   - Ensure Poppler is installed and the path is correctly set in `api_server.py`
   - On Windows, use raw strings for the path (e.g., `r"C:\path\to\poppler\bin"`)

2. **Model loading issues**
   - Check your internet connection for the first run
   - Ensure you have sufficient disk space for the model cache (~4GB)

3. **Memory issues**
   - The model requires significant RAM (recommended: 8GB+)
   - Process larger documents in smaller batches if needed

## License

[Specify your license here]

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Support

For support, please open an issue in the GitHub repository.
