from flask import Flask, request, jsonify
import os
import time
from werkzeug.utils import secure_filename
from invoice_processor import InvoiceProcessor
import secrets

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Set the poppler path as in your script
POPPLER_PATH = r"poppler/Library/bin"
processor = InvoiceProcessor(poppler_path=POPPLER_PATH)
processor.setup_model()

API_KEYS_FILE = 'api_keys.txt'
ADMIN_KEY = os.environ.get('ADMIN_KEY', 'admin123')

def load_api_keys():
    if not os.path.exists(API_KEYS_FILE):
        return set()
    with open(API_KEYS_FILE, 'r') as f:
        return set(line.strip() for line in f if line.strip())

def save_api_key(new_key):
    with open(API_KEYS_FILE, 'a') as f:
        f.write(new_key + '\n')

@app.route('/generate_key', methods=['POST'])
def generate_key():
    admin_key = request.headers.get('x-admin-key')
    if admin_key != ADMIN_KEY:
        return jsonify({'success': False, 'error': 'Invalid or missing admin key'}), 401
    new_key = secrets.token_urlsafe(24)
    save_api_key(new_key)
    return jsonify({'success': True, 'api_key': new_key})

@app.route('/extract', methods=['POST'])
def extract_invoice():
    # API key check
    req_key = request.headers.get('x-api-key')
    valid_keys = load_api_keys()
    if req_key not in valid_keys:
        return jsonify({'success': False, 'error': 'Invalid or missing API key'}), 401
    
    # Check if it's form-data or binary
    content_type = request.headers.get('content-type', '').lower()
    
    if content_type.startswith('multipart/form-data'):
        # ✅ ORIGINAL FORM-DATA LOGIC (unchanged)
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file part in request'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No selected file'}), 400
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        save_path = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{filename}")
        file.save(save_path)
    else:
        # 🆕 NEW BINARY LOGIC (only addition)
        binary_data = request.get_data()
        if not binary_data:
            return jsonify({'success': False, 'error': 'No binary data in request body'}), 400
        
        # Get filename from header or use default
        filename = request.headers.get('x-filename', 'uploaded_file.pdf')
        filename = secure_filename(filename)
        timestamp = int(time.time())
        save_path = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{filename}")
        
        # Save binary data
        with open(save_path, 'wb') as f:
            f.write(binary_data)

    # ✅ ORIGINAL PROCESSING LOGIC (unchanged)
    result = processor.process_single_document(save_path)
    if result.get('success'):
        # Save output JSON
        base_name = os.path.splitext(filename)[0]
        invoice_num = result["data"].get('INVOICE_NUMBER', 'unknown')
        clean_invoice = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in str(invoice_num))
        output_filename = f"{base_name}_{clean_invoice}_{timestamp}.json"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        with open(output_path, 'w') as f:
            import json
            json.dump(result["data"], f, indent=2)
        result['saved_path'] = output_path
        return jsonify(result)
    else:
        return jsonify(result), 500

if __name__ == '__main__':
    # ✅ ORIGINAL STARTUP (unchanged)
    app.run(host='0.0.0.0', port=5000, debug=False)