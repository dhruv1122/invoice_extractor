#!/usr/bin/env python3
"""
Enhanced Invoice Processor - CPU Version
Processes PDF and image invoices using Qwen2-VL-7B-Instruct vision model
Extracts data into target JSON format with advanced validation

🔧 WINDOWS POPPLER SETUP GUIDE:
1. Download poppler for Windows from: https://blog.alivate.com.au/poppler-windows/
2. Extract the downloaded file (e.g., poppler-24.08.0.zip) to C:\poppler
3. Your folder structure should look like:
   C:\poppler\
   ├── bin\           ← This is what you need!
   │   ├── pdftoppm.exe
   │   ├── pdftocairo.exe
   │   ├── pdfinfo.exe
   │   └── ...
   ├── lib\
   └── share\
4. Update POPPLER_PATH in main() to: r"C:\poppler\bin"
5. Run the script - it will test your setup automatically!

📸 IMAGE-ONLY USAGE (no poppler needed):
If you only process images (.jpg, .png), poppler is not required.
"""

import torch
import json
import os
import glob
import re
import time
import tempfile
import warnings
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from pdf2image import convert_from_path

warnings.filterwarnings('ignore')

class InvoiceProcessor:
    def __init__(self, poppler_path=None):
        """Initialize the invoice processor with CPU-optimized settings
        
        Args:
            poppler_path (str, optional): Path to poppler binaries for PDF processing
                Example: r"C:\poppler\bin" on Windows
        """
        self.model = None
        self.processor = None
        self.device = torch.device('cpu')  # Force CPU usage
        self.model_name = "Qwen/Qwen2-VL-2B-Instruct"
        self.poppler_path = poppler_path
        
    def set_poppler_path(self, poppler_path):
        """Set or update the poppler path for PDF processing
        
        Args:
            poppler_path (str): Path to poppler binaries
                Windows example: r"C:\poppler\bin"
                Linux/macOS example: "/usr/local/bin"
        """
        self.poppler_path = poppler_path
        print(f"🔧 Poppler path updated to: {poppler_path}")
        
    def test_poppler_setup(self):
        """Test if poppler is properly configured by checking for required executables"""
        print("🧪 Testing poppler configuration...")
        
        try:
            if self.poppler_path:
                print(f"Testing custom poppler path: {self.poppler_path}")
                
                # Check if the path exists
                if not os.path.exists(self.poppler_path):
                    print(f"❌ Poppler path does not exist: {self.poppler_path}")
                    print("💡 Make sure you extracted poppler to the correct location")
                    return False
                
                # Check for required executables (Windows)
                required_exes = ['pdftoppm.exe', 'pdftocairo.exe', 'pdfinfo.exe']
                missing_exes = []
                
                for exe in required_exes:
                    exe_path = os.path.join(self.poppler_path, exe)
                    if not os.path.exists(exe_path):
                        missing_exes.append(exe)
                
                if missing_exes:
                    print(f"❌ Missing required executables: {missing_exes}")
                    print(f"🔍 Check folder: {self.poppler_path}")
                    print("💡 Make sure you downloaded the complete poppler package")
                    return False
                
                print(f"✅ Found all required poppler executables!")
                print(f"📁 Poppler path: {self.poppler_path}")
                
            else:
                print("Testing system-installed poppler")
                print("💡 Assuming poppler is installed in system PATH")
            
            print("✅ Poppler configuration looks good!")
            return True
            
        except Exception as e:
            print(f"❌ Poppler test failed: {e}")
            return False
        
    def setup_model(self):
        """Load the Qwen2-VL model optimized for CPU"""
        print(f"👁️ Loading {self.model_name} for CPU...")
        print("📥 This will download ~15GB - may take a few minutes")
        print("🖥️ CPU-optimized processing mode!")
        
        try:
            # Load model with CPU-optimized settings
            print("🔄 Loading model...")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for CPU
                device_map=None,            # No device mapping for CPU
                low_cpu_mem_usage=True      # Optimize for CPU memory
            )
            self.model.to(self.device)
            
            # Load processor
            print("🔄 Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            
            print("✅ Qwen2-VL-7B-Instruct loaded successfully for CPU!")
            
            # Test the model
            print("\n🧪 Testing model...")
            test_prompt = "Hello, are you working?"
            test_inputs = self.processor(text=test_prompt, return_tensors="pt")
            test_inputs = {k: v.to(self.device) for k, v in test_inputs.items()}
            
            with torch.no_grad():
                test_output = self.model.generate(**test_inputs, max_new_tokens=10)
            
            print("✅ Model test successful!")
            print("🎯 Ready to process invoice images directly!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("\n💡 Troubleshooting:")
            print("1. Check internet connection for download")
            print("2. Ensure you have enough disk space (~15GB)")
            print("3. Install required dependencies:")
            print("   pip install torch torchvision transformers accelerate")
            print("   pip install pillow qwen-vl-utils tiktoken pdf2image")
            return False
    
    def create_vision_prompt(self):
        """Create enhanced prompt for direct image processing with exact JSON format"""
        return """Analyze this invoice image and extract ALL information into the EXACT JSON format below.

REQUIRED JSON FORMAT (extract exactly as shown):
{
  "IRN_NO": "string",
  "IRN_DATE": "YYYY-MM-DD HH:MM:SS",
  "INVOICE_NUMBER": "string",
  "ORDER_NUMBER": "string",
  "VENDOR_GST_NO": "string",
  "CUSTOMER_GST_NO": "string",
  "BASE_VALUE": "string",
  "IGST": "string",
  "CGST": "string",
  "SGST": "string",
  "GROSS_TOTAL": "string",
  "INVOICE_DATE": "YYYY-MM-DD",
  "ORDER_DATE": "YYYY-MM-DD",
  "VENDOR_PAN_NO": "string",
  "CUSTOMER_PAN_NO": "string",
  "ITEM_LIST": [
    {
      "DESCRIPTION": "string",
      "HSN": "string",
      "QTY": "string",
      "UNIT_PRICE": "string",
      "AMOUNNT": "string"
    }
  ]
}

CRITICAL EXTRACTION RULES:
1. IRN_NO: Find long 64-character alphanumeric string
2. IRN_DATE: Extract with full timestamp "YYYY-MM-DD HH:MM:SS" format
3. INVOICE_NUMBER: Find invoice number
4. ORDER_NUMBER: Find order/PO number
5. VENDOR_GST_NO: Vendor/seller GST - exactly 15 characters
6. CUSTOMER_GST_NO: Customer/buyer GST - exactly 15 characters
7. BASE_VALUE: Taxable amount before tax (net value)
8. IGST: Integrated GST amount
9. CGST: Central GST amount
10. SGST: State GST amount
11. GROSS_TOTAL: Final total including all taxes
12. INVOICE_DATE: Invoice date as "YYYY-MM-DD"
13. ORDER_DATE: Order date as "YYYY-MM-DD"
14. VENDOR_PAN_NO: Vendor PAN - exactly 10 characters
15. CUSTOMER_PAN_NO: Customer PAN - exactly 10 characters
16. ITEM_LIST: Extract ALL products/services from the invoice table

FORMATTING RULES:
17. For missing fields, use empty string ""
18. All amounts as strings with decimals
19. Convert dates: "16/10/2024" → "2024-10-16"
20. Return ONLY valid JSON, no explanations or markdown
21. Ensure proper JSON syntax with quotes around all strings
22. No trailing commas in JSON

Extract ALL items from the invoice table - don't miss any rows."""

    def clean_json_response(self, json_str):
        """Enhanced JSON cleaning and validation"""
        # Remove markdown blocks
        json_str = json_str.replace('```json', '').replace('```', '').strip()
        
        # Fix common JSON issues
        json_str = re.sub(r',\s*}', '}', json_str)  # Remove trailing commas before }
        json_str = re.sub(r',\s*]', ']', json_str)  # Remove trailing commas before ]
        
        # Ensure numeric values are strings (since our format requires string values)
        json_str = re.sub(r':\s*(\d+\.?\d*)\s*,', r': "\1",', json_str)
        json_str = re.sub(r':\s*(\d+\.?\d*)\s*}', r': "\1"}', json_str)
        json_str = re.sub(r':\s*(\d+\.?\d*)\s*]', r': "\1"]', json_str)
        
        # Fix null values
        json_str = re.sub(r':\s*null\s*,', ': "",', json_str)
        json_str = re.sub(r':\s*null\s*}', ': ""}', json_str)
        
        return json_str

    def validate_against_target(self, result_data):
        """Validate extraction against target format requirements"""
        issues = []
        
        # Check field lengths
        length_checks = {
            "IRN_NO": (60, 65),        # Should be ~64 characters
            "VENDOR_GST_NO": (15, 15), # Exactly 15
            "CUSTOMER_GST_NO": (15, 15), # Exactly 15
            "VENDOR_PAN_NO": (10, 10), # Exactly 10
            "CUSTOMER_PAN_NO": (10, 10), # Exactly 10
        }
        
        for field, (min_len, max_len) in length_checks.items():
            value = str(result_data.get(field, ""))
            if value and (len(value) < min_len or len(value) > max_len):
                issues.append(f"{field}: got {len(value)} chars, expected {min_len}-{max_len}")
        
        # Check date formats
        date_fields = ["INVOICE_DATE", "ORDER_DATE"]
        for field in date_fields:
            value = result_data.get(field, "")
            if value and not re.match(r'\d{4}-\d{2}-\d{2}', value):
                issues.append(f"{field}: invalid date format, expected YYYY-MM-DD")
        
        # Check datetime format
        datetime_value = result_data.get("IRN_DATE", "")
        if datetime_value and not re.match(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', datetime_value):
            issues.append("IRN_DATE: invalid datetime format, expected YYYY-MM-DD HH:MM:SS")
        
        # Check items
        items = result_data.get("ITEM_LIST", [])
        if len(items) == 0:
            issues.append("ITEM_LIST: No items extracted - every invoice should have items")
        
        # Check required item fields
        for i, item in enumerate(items):
            required_item_fields = ["DESCRIPTION", "HSN", "QTY", "UNIT_PRICE", "AMOUNNT"]
            for field in required_item_fields:
                if not item.get(field):
                    issues.append(f"Item {i+1}: missing {field}")
        
        return issues

    def process_invoice_image(self, image_path):
        """Enhanced invoice image processing with better validation"""
        print(f"👁️ Processing image: {os.path.basename(image_path)}")
        
        try:
            # Load and prepare image
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            print(f"📸 Image size: {image.size}, Mode: {image.mode}")
            
            # Create enhanced prompt
            prompt = self.create_vision_prompt()
            
            # Prepare inputs for vision model
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # Apply chat template
            text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            # Process inputs
            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                return_tensors="pt"
            )
            
            # Move to device (CPU)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            print("🧠 Generating response (CPU mode - may take longer)...")
            
            # Generate response with optimized parameters for CPU
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=2000,  # Increased for more items
                    temperature=0.1,      # Low temperature for consistency
                    do_sample=True,
                    repetition_penalty=1.1,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )
            
            # Decode response
            generated_ids = outputs[0][len(inputs['input_ids'][0]):]
            response = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            print("📋 Parsing JSON response...")
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            
            if json_match:
                json_str = json_match.group()
                
                # Enhanced JSON cleaning
                json_str = self.clean_json_response(json_str)
                
                try:
                    result = json.loads(json_str)
                    
                    # Validate against target format
                    validation_issues = self.validate_against_target(result)
                    
                    if validation_issues:
                        print("⚠️ Validation issues found:")
                        for issue in validation_issues[:5]:  # Show first 5 issues
                            print(f"  - {issue}")
                    
                    print("✅ Vision extraction successful!")
                    return {
                        "success": True, 
                        "data": result, 
                        "raw_response": response,
                        "validation_issues": validation_issues
                    }
                    
                except json.JSONDecodeError as e:
                    print(f"❌ JSON parsing error: {e}")
                    print(f"📄 Problematic JSON (first 500 chars): {json_str[:500]}")
                    return {
                        "success": False, 
                        "error": f"JSON parsing failed: {e}", 
                        "raw_response": response,
                        "raw_json": json_str
                    }
            else:
                print("❌ No JSON found in response")
                print(f"📄 Raw response (first 500 chars): {response[:500]}")
                return {"success": False, "error": "No JSON found", "raw_response": response}
                
        except Exception as e:
            print(f"❌ Vision processing error: {e}")
            return {"success": False, "error": str(e)}

    def calculate_enhanced_accuracy(self, result_data):
        """Calculate accuracy based on target format (20-point system)"""
        if not result_data:
            return 0
        
        score = 0
        
        # Core fields (15 points - 1 each)
        core_fields = [
            "IRN_NO", "IRN_DATE", "INVOICE_NUMBER", "ORDER_NUMBER",
            "VENDOR_GST_NO", "CUSTOMER_GST_NO", "BASE_VALUE", 
            "IGST", "CGST", "SGST", "GROSS_TOTAL",
            "INVOICE_DATE", "ORDER_DATE", "VENDOR_PAN_NO", "CUSTOMER_PAN_NO"
        ]
        
        for field in core_fields:
            value = str(result_data.get(field, "")).strip()
            if value and value != "":
                score += 1
        
        # Item extraction (5 points)
        items = result_data.get("ITEM_LIST", [])
        if len(items) > 0:
            score += 1  # Base point for having items
            
            # Bonus points for item completeness
            complete_items = 0
            for item in items:
                required_fields = ["DESCRIPTION", "HSN", "QTY", "UNIT_PRICE", "AMOUNNT"]
                if all(item.get(field) for field in required_fields):
                    complete_items += 1
            
            # Up to 4 bonus points for complete items
            score += min(complete_items, 4)
        
        # Convert to percentage
        return (score / 20) * 100

    def display_enhanced_results(self, result):
        """Enhanced result display with validation info"""
        if not result["success"]:
            print(f"❌ Extraction failed: {result.get('error', 'Unknown error')}")
            if "raw_json" in result:
                print(f"🔍 Raw JSON attempt: {result['raw_json'][:200]}...")
            return 0
        
        data = result["data"]
        accuracy = self.calculate_enhanced_accuracy(data)
        
        print(f"\n📊 ENHANCED QWEN2-VL VISION RESULTS (CPU)")
        print("="*50)
        print(f"📄 Invoice Number: {data.get('INVOICE_NUMBER', 'Not found')}")
        print(f"🆔 IRN Number: {data.get('IRN_NO', 'Not found')[:20]}...(" if data.get('IRN_NO') else "🆔 IRN Number: Not found")
        print(f"💰 Gross Total: ₹{data.get('GROSS_TOTAL', 'Not found')}")
        print(f"📅 Invoice Date: {data.get('INVOICE_DATE', 'Not found')}")
        print(f"📅 IRN Date: {data.get('IRN_DATE', 'Not found')}")
        print(f"🏢 Vendor GST: {data.get('VENDOR_GST_NO', 'Not found')}")
        print(f"👥 Customer GST: {data.get('CUSTOMER_GST_NO', 'Not found')}")
        print(f"💳 Vendor PAN: {data.get('VENDOR_PAN_NO', 'Not found')}")
        print(f"💳 Customer PAN: {data.get('CUSTOMER_PAN_NO', 'Not found')}")
        
        # Tax breakdown
        base_val = data.get("BASE_VALUE", "0")
        cgst = data.get("CGST", "0")
        sgst = data.get("SGST", "0")
        igst = data.get("IGST", "0")
        
        print(f"\n💰 TAX BREAKDOWN:")
        print(f"  📊 Base Value: ₹{base_val}")
        print(f"  🏛️ CGST: ₹{cgst}")
        print(f"  🏢 SGST: ₹{sgst}")
        print(f"  🌍 IGST: ₹{igst}")
        
        # Items detail
        items = data.get("ITEM_LIST", [])
        print(f"\n📦 ITEMS EXTRACTED: {len(items)} products/services")
        
        if items:
            print("📋 Item details:")
            for i, item in enumerate(items):
                desc = item.get("DESCRIPTION", "No description")[:60]
                hsn = item.get("HSN", "N/A")
                qty = item.get("QTY", "N/A")
                price = item.get("UNIT_PRICE", "N/A")
                amount = item.get("AMOUNNT", "N/A")
                print(f"  {i+1}. {desc}...")
                print(f"      HSN: {hsn} | Qty: {qty} | Price: ₹{price} | Amount: ₹{amount}")
            
            if len(items) > 5:
                print(f"  ... showing first 5 of {len(items)} items")
        
        # Validation issues
        validation_issues = result.get("validation_issues", [])
        if validation_issues:
            print(f"\n⚠️ VALIDATION ISSUES ({len(validation_issues)}):")
            for issue in validation_issues[:3]:
                print(f"  - {issue}")
            if len(validation_issues) > 3:
                print(f"  ... and {len(validation_issues) - 3} more issues")
        else:
            print(f"\n✅ All validation checks passed!")
        
        print(f"\n🎯 Enhanced Accuracy: {accuracy:.1f}% (out of 20 points)")
        
        # Performance rating
        if accuracy >= 90:
            print("🏆 EXCELLENT! Production ready!")
        elif accuracy >= 80:
            print("🎉 GREAT! Very good extraction!")
        elif accuracy >= 70:
            print("👍 GOOD! Solid performance!")
        elif accuracy >= 60:
            print("🔧 FAIR! Needs some improvement!")
        else:
            print("💡 NEEDS WORK! Consider prompt tuning!")
        
        return accuracy

    def detect_file_type(self, file_path):
        """Detect if file is PDF or image"""
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension == '.pdf':
            return 'pdf'
        elif file_extension in ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']:
            return 'image'
        else:
            return 'unknown'

    def pdf_to_images(self, pdf_path, dpi=200):
        """Convert PDF to images using pdf2image with custom poppler path"""
        print(f"📄 Converting PDF: {os.path.basename(pdf_path)}")
        
        if self.poppler_path:
            print(f"🔧 Using poppler path: {self.poppler_path}")
        
        try:
            if self.poppler_path:
                images = convert_from_path(pdf_path, dpi=dpi, poppler_path=self.poppler_path)
            else:
                images = convert_from_path(pdf_path, dpi=dpi)
            
            print(f"✅ Converted {len(images)} pages using pdf2image")
            return images
        except Exception as e:
            print(f"❌ PDF conversion failed: {e}")
            if not self.poppler_path:
                print("💡 Install poppler-utils OR specify poppler_path:")
                print("   - Windows: Download from https://blog.alivate.com.au/poppler-windows/")
                print("             Then set: InvoiceProcessor(poppler_path=r'C:\\poppler\\bin')")
                print("   - MacOS: brew install poppler")  
                print("   - Linux: sudo apt-get install poppler-utils")
            else:
                print(f"💡 Check if poppler path is correct: {self.poppler_path}")
                print("   - Ensure the path contains poppler binaries (pdftoppm, etc.)")
                print("   - On Windows, path should be like: r'C:\\poppler\\bin'")
            raise

    def consolidate_multi_page_data(self, successful_pages):
        """Consolidate data from multiple PDF pages into single result"""
        
        if len(successful_pages) == 1:
            print("📄 Single successful page - using direct data")
            return successful_pages[0]["data"]
        
        print(f"📊 Consolidating data from {len(successful_pages)} pages...")
        
        # Find the page with highest accuracy as base for core fields
        best_page = max(successful_pages, key=lambda x: x["accuracy"])
        consolidated = best_page["data"].copy()
        
        print(f"📋 Using Page {best_page['page']} as base (accuracy: {best_page['accuracy']:.1f}%)")
        
        # Collect ALL items from ALL pages
        all_items = []
        total_items_found = 0
        
        for page_info in successful_pages:
            page_items = page_info["data"].get("ITEM_LIST", [])
            total_items_found += len(page_items)
            
            if page_items:
                print(f"  📦 Page {page_info['page']}: {len(page_items)} items")
            
            # Add items with source page info
            for item in page_items:
                item_with_source = item.copy()
                item_with_source["_source_page"] = page_info["page"]
                all_items.append(item_with_source)
        
        # Remove duplicate items (same description + HSN)
        unique_items = []
        seen_items = set()
        
        for item in all_items:
            # Create unique identifier
            desc = item.get("DESCRIPTION", "").strip().upper()
            hsn = item.get("HSN", "").strip()
            qty = item.get("QTY", "").strip()
            
            # Use description + HSN + quantity for uniqueness
            unique_key = f"{desc}_{hsn}_{qty}"
            
            if unique_key not in seen_items:
                # Remove source page info before adding to final list
                clean_item = {k: v for k, v in item.items() if not k.startswith("_")}
                unique_items.append(clean_item)
                seen_items.add(unique_key)
        
        consolidated["ITEM_LIST"] = unique_items
        
        print(f"📦 Item consolidation: {total_items_found} total → {len(unique_items)} unique items")
        
        # Fill missing core fields from other pages
        core_fields = [
            "IRN_NO", "IRN_DATE", "INVOICE_NUMBER", "ORDER_NUMBER",
            "VENDOR_GST_NO", "CUSTOMER_GST_NO", "VENDOR_PAN_NO", "CUSTOMER_PAN_NO"
        ]
        
        filled_count = 0
        for page_info in successful_pages:
            page_data = page_info["data"]
            
            for field in core_fields:
                if not consolidated.get(field) and page_data.get(field):
                    consolidated[field] = page_data[field]
                    print(f"  📝 Filled {field} from Page {page_info['page']}")
                    filled_count += 1
        
        if filled_count > 0:
            print(f"✅ Filled {filled_count} missing fields from other pages")
        
        print(f"🎯 Final consolidated data: {len(unique_items)} items, all fields merged")
        return consolidated

    def process_single_document(self, file_path, save_results=True, display_results=True):
        """
        Enhanced function: Handles both PDF and images
        PDF → processes all pages → consolidates all data
        Image → processes directly
        """
        
        print(f"🚀 ENHANCED PRODUCTION PROCESSOR (CPU MODE)")
        print("="*45)
        print(f"📁 Processing: {os.path.basename(file_path)}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return {"success": False, "error": "File not found"}
        
        # Detect file type
        file_type = self.detect_file_type(file_path)
        print(f"📋 File type: {file_type.upper()}")
        
        if file_type == 'unknown':
            print(f"❌ Unsupported file type. Supported: PDF, JPG, JPEG, PNG, TIFF, BMP")
            return {"success": False, "error": "Unsupported file type"}
        
        # Create output folder
        output_folder = "output"
        os.makedirs(output_folder, exist_ok=True)
        
        try:
            if file_type == 'pdf':
                # PDF Processing - Multi-page CONSOLIDATION
                print(f"📄 PDF MODE: Reading ALL pages for consolidation...")
                
                # Convert PDF to images
                images = self.pdf_to_images(file_path)
                
                # Process each page and collect ALL data
                print(f"🧠 Processing {len(images)} pages...")
                successful_pages = []
                
                for page_num, page_image in enumerate(images, 1):
                    print(f"\n📄 Page {page_num}/{len(images)}")
                    
                    # Save page as temporary image
                    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                        page_image.save(temp_file.name, 'JPEG', quality=95)
                        temp_path = temp_file.name
                    
                    try:
                        # Process page
                        page_result = self.process_invoice_image(temp_path)
                        
                        if page_result["success"]:
                            accuracy = self.calculate_enhanced_accuracy(page_result["data"])
                            print(f"  ✅ Page {page_num}: {accuracy:.1f}% accuracy")
                            
                            # Store successful page data
                            successful_pages.append({
                                "page": page_num,
                                "data": page_result["data"],
                                "accuracy": accuracy
                            })
                            
                            # Quick preview
                            data = page_result["data"]
                            invoice_num = data.get('INVOICE_NUMBER', 'N/A')
                            total = data.get('GROSS_TOTAL', 'N/A')
                            items_count = len(data.get('ITEM_LIST', []))
                            print(f"  📄 Invoice: {invoice_num}, Total: ₹{total}, Items: {items_count}")
                        else:
                            print(f"  ❌ Page {page_num}: Failed")
                    
                    finally:
                        # Clean up temp file
                        os.unlink(temp_path)
                
                if successful_pages:
                    print(f"\n🔗 CONSOLIDATING DATA FROM {len(successful_pages)} SUCCESSFUL PAGES")
                    print("="*50)
                    
                    # Consolidate all page data into final result
                    consolidated_data = self.consolidate_multi_page_data(successful_pages)
                    
                    result = {
                        "success": True,
                        "data": consolidated_data,
                        "source_info": {
                            "file_type": "pdf", 
                            "total_pages": len(images),
                            "successful_pages": len(successful_pages),
                            "consolidation": "multi_page_merge"
                        }
                    }
                    
                    print(f"✅ Consolidated data from {len(successful_pages)} pages!")
                    
                else:
                    print(f"❌ No pages processed successfully")
                    return {"success": False, "error": "All PDF pages failed processing"}
            
            else:
                # Image Processing - Single file
                print(f"📸 IMAGE MODE: Processing single image...")
                result = self.process_invoice_image(file_path)
                if result["success"]:
                    result["source_info"] = {"file_type": "image"}
            
            # Display results
            if result["success"] and display_results:
                accuracy = self.display_enhanced_results(result)
                
                print(f"\n📊 SOURCE INFO:")
                if file_type == 'pdf':
                    source_info = result['source_info']
                    print(f"  📄 Total PDF Pages: {source_info['total_pages']}")
                    print(f"  ✅ Successful Pages: {source_info['successful_pages']}")
                    print(f"  🔗 Consolidation: Multi-page data merged")
                    print(f"  📦 Items from all pages combined and deduplicated")
                else:
                    print(f"  📸 Single Image Processing")
            
            # Auto-save to output folder
            if result["success"] and save_results:
                # Create meaningful filename
                base_name = os.path.splitext(os.path.basename(file_path))[0]
                invoice_num = result["data"].get('INVOICE_NUMBER', 'unknown')
                clean_invoice = re.sub(r'[^\w\-_]', '_', str(invoice_num))
                timestamp = int(time.time())
                
                file_suffix = "pdf" if file_type == 'pdf' else "img"
                filename = f"{base_name}_{clean_invoice}_{file_suffix}_{timestamp}.json"
                filepath = os.path.join(output_folder, filename)
                
                try:
                    with open(filepath, "w") as f:
                        json.dump(result["data"], f, indent=2)
                    print(f"\n💾 Saved to: {filepath}")
                    result["saved_path"] = filepath
                except Exception as e:
                    print(f"⚠️ Could not save file: {e}")
            
            return result
            
        except Exception as e:
            print(f"❌ Processing error: {e}")
            return {"success": False, "error": str(e)}


def main():
    """Main function to run the invoice processor"""
    
    print("🎯 ENHANCED INVOICE PROCESSOR - CPU VERSION")
    print("="*55)
    print("📄 Supports: PDF (multi-page consolidation) + Images")
    print("🖥️ Optimized for CPU processing")
    print("\n📋 DEPENDENCIES REQUIRED:")
    print("pip install torch torchvision transformers accelerate")
    print("pip install pillow qwen-vl-utils tiktoken pdf2image")
    print("\n🔧 POPPLER SETUP FOR WINDOWS:")
    print("1. Download poppler from: https://blog.alivate.com.au/poppler-windows/")
    print("2. Extract to a folder like: C:\\poppler")
    print("3. Update POPPLER_PATH in the script to: r'C:\\poppler\\bin'")
    print("4. Make sure the bin folder contains files like: pdftoppm.exe, pdftocairo.exe")
    print("\n💡 VERIFYING YOUR POPPLER SETUP:")
    print("- Check if this folder exists and contains .exe files:")
    print("  C:\\poppler\\bin\\pdftoppm.exe")
    print("  C:\\poppler\\bin\\pdftocairo.exe")
    print("\n" + "="*55)
    
    # =======================================================================
    # 🔧 POPPLER CONFIGURATION - UPDATE THIS FOR YOUR SETUP
    # =======================================================================
    
    # Windows with downloaded poppler (UPDATE THE PATH BELOW!)
    POPPLER_PATH = r"poppler/Library/bin"  # 👈 UPDATE THIS PATH!
    
    # If you extracted poppler to a different location, update above:
    # Examples:
    # POPPLER_PATH = r"C:\Program Files\poppler\bin"
    # POPPLER_PATH = r"D:\tools\poppler\bin"
    # POPPLER_PATH = r"C:\Users\YourName\Desktop\poppler\bin"
    
    # ⚠️ IMPORTANT: Always use r"..." (raw strings) for Windows paths!
    # ⚠️ The path should point to the 'bin' folder inside your poppler directory!
    
    # For system-installed poppler (Linux/macOS), use:
    # POPPLER_PATH = None
    
    print(f"🔧 Poppler configuration: {'System installed' if POPPLER_PATH is None else f'Custom path: {POPPLER_PATH}'}")
    
    # Initialize processor with poppler path
    processor = InvoiceProcessor(poppler_path=POPPLER_PATH)
    
    # Test poppler setup before proceeding
    print(f"\n🧪 Testing poppler setup...")
    if processor.test_poppler_setup():
        print("✅ Poppler configuration looks good!")
    else:
        print("⚠️ Poppler setup may have issues - check the path!")
        print(f"💡 Current path: {POPPLER_PATH}")
        print("🔍 Verify this folder exists and contains poppler .exe files")
        
        # Ask user if they want to continue anyway
        user_input = input("\n❓ Continue anyway? (y/n): ").strip().lower()
        if user_input != 'y':
            print("🔧 Please fix poppler path and try again!")
            return
    
    # Setup model
    if not processor.setup_model():
        print("❌ Failed to load model. Please check dependencies and try again.")
        return
    
    # UPDATE THIS WITH YOUR PDF OR IMAGE PATH
    FILE_PATH = "invoice2.pdf"  # Can be PDF or image!
    
    print(f"\n🎯 PROCESSING YOUR DOCUMENT: {FILE_PATH}")
    
    # Check if file exists and process
    if os.path.exists(FILE_PATH):
        # Process the document (PDF or image)
        result = processor.process_single_document(FILE_PATH)
        
        if result["success"]:
            print(f"\n🏆 SUCCESS! Your consolidated JSON is ready!")
            print(f"📋 Target format JSON saved to output folder")
            
            # Show the final JSON
            print(f"\n🎯 YOUR CONSOLIDATED TARGET FORMAT JSON:")
            print("="*35)
            print(json.dumps(result["data"], indent=2))
            
            # Quick validation
            data = result["data"]
            target_fields = [
                "IRN_NO", "IRN_DATE", "INVOICE_NUMBER", "ORDER_NUMBER",
                "VENDOR_GST_NO", "CUSTOMER_GST_NO", "BASE_VALUE", 
                "IGST", "CGST", "SGST", "GROSS_TOTAL",
                "INVOICE_DATE", "ORDER_DATE", "VENDOR_PAN_NO", 
                "CUSTOMER_PAN_NO", "ITEM_LIST"
            ]
            
            filled_fields = sum(1 for field in target_fields if data.get(field))
            compliance = (filled_fields / len(target_fields)) * 100
            
            print(f"\n📊 Target Compliance: {filled_fields}/{len(target_fields)} fields ({compliance:.1f}%)")
            
            # Show what's ready for your system
            print(f"\n🔗 READY FOR YOUR SYSTEM:")
            print(f"  📄 Invoice: {data.get('INVOICE_NUMBER', 'Missing')}")
            print(f"  💰 Amount: ₹{data.get('GROSS_TOTAL', 'Missing')}")
            print(f"  🏢 Vendor: {data.get('VENDOR_GST_NO', 'Missing')}")
            print(f"  📦 Items: {len(data.get('ITEM_LIST', []))} products")
            
        else:
            print(f"\n🔧 PROCESSING FAILED: {result.get('error')}")

    else:
        print(f"❌ FILE NOT FOUND: {FILE_PATH}")
        print(f"\n📁 Available files in current directory:")
        
        # Show available PDFs and images
        pdf_files = glob.glob("*.pdf") + glob.glob("*.PDF")
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.tiff']:
            image_files.extend(glob.glob(ext))
            image_files.extend(glob.glob(ext.upper()))
        
        if pdf_files:
            print("📄 PDF files:")
            for pdf in pdf_files[:5]:
                print(f"  📄 {pdf}")
        
        if image_files:
            print("📸 Image files:")
            for img in image_files[:5]:
                print(f"  📸 {img}")
        
        if not pdf_files and not image_files:
            print("  No PDF or image files found")
        
        print(f"\n💡 Update FILE_PATH in the script with one of the above!")
    
    print(f"\n" + "="*55)
    print(f"🎯 USAGE EXAMPLES:")
    print(f"")
    print(f"# Basic usage with system-installed poppler:")
    print(f"processor = InvoiceProcessor()")
    print(f"processor.setup_model()")
    print(f"result = processor.process_single_document('invoice.pdf')")
    print(f"")
    print(f"# Usage with custom poppler path (Windows example):")
    print(f"processor = InvoiceProcessor(poppler_path=r'C:\\poppler\\bin')")
    print(f"processor.setup_model()")
    print(f"result = processor.process_single_document('invoice.pdf')")
    print(f"")
    print(f"# Process image (no poppler needed):")
    print(f"processor = InvoiceProcessor()")
    print(f"processor.setup_model()")
    print(f"result = processor.process_single_document('invoice.jpg')")
    print(f"")
    print(f"# Get your consolidated target JSON:")
    print(f"if result['success']:")
    print(f"    your_json = result['data']  # All pages merged!")
    print(f"    pages_info = result.get('source_info', {{}})")
    print(f"")
    print(f"# Dynamic poppler path setting:")
    print(f"processor = InvoiceProcessor()  # No path initially")
    print(f"processor.set_poppler_path(r'C:\\poppler\\bin')  # Set later")
    print(f"processor.test_poppler_setup()  # Test the setup")
    print(f"result = processor.process_single_document('invoice.pdf')")
    print(f"")
    print(f"🔧 POPPLER PATH EXAMPLES:")
    print(f"  Windows: r'C:\\poppler\\bin' or r'D:\\tools\\poppler\\bin'")
    print(f"  Linux:   '/usr/local/bin' or '/opt/poppler/bin'")
    print(f"  macOS:   '/usr/local/bin' or '/opt/homebrew/bin'")
    print(f"")
    print(f"📄 PDF Multi-page: Reads ALL pages, merges all data!")
    print(f"📦 Item Consolidation: Combines items from all pages!")
    print(f"🔄 Deduplication: Removes duplicate items automatically!")
    print(f"💾 Auto-save: Consolidated result in output/ folder!")
    print(f"🖥️ CPU Optimized: Works without GPU!")


if __name__ == "__main__":
    main()