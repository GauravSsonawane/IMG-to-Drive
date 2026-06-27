"""
Render LLM analysis text as a large-font image for Telegram.

The image uses a dark theme with large, readable fonts so the user can
view answers from a distance on their phone. Each image page is sized
to fit comfortably on a phone screen.

Produces one or more JPEG images (split by page if the content is long).
"""

import os
import re
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ── Configuration ─────────────────────────────────────────────────────────────

# Image dimensions (portrait, optimized for phone viewing)
IMG_WIDTH = 1080
PADDING = 40
TEXT_AREA_WIDTH = IMG_WIDTH - 2 * PADDING

# Font sizes (large for distance viewing)
HEADING_SIZE = 38
TEXT_SIZE = 30
CODE_SIZE = 26
SMALL_SIZE = 22

# Colors (dark theme — easy on eyes)
BG_COLOR = (30, 30, 40)          # Dark navy
TEXT_COLOR = (230, 230, 230)     # Light gray
HEADING_COLOR = (100, 200, 255)  # Bright blue
CODE_BG_COLOR = (45, 45, 60)    # Slightly lighter navy
CODE_TEXT_COLOR = (180, 255, 180)  # Light green
BULLET_COLOR = (255, 180, 100)   # Orange
DIVIDER_COLOR = (80, 80, 100)    # Subtle gray
ACCENT_COLOR = (255, 130, 80)    # Orange accent
BOLD_COLOR = (255, 255, 255)     # White for bold

# Max image height per page (avoids huge images that Telegram can't display)
MAX_PAGE_HEIGHT = 4000

# Output directory
OUTPUT_DIR = Path(__file__).resolve().parent / "screenshots"


# ── Font loading ──────────────────────────────────────────────────────────────

def _load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """Try to load a system font, fall back to default."""
    candidates = [name, f"{name}.ttf", f"C:/Windows/Fonts/{name}.ttf"]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


# Pre-load fonts
FONT_HEADING = _load_font("segoeuib", HEADING_SIZE)   # Segoe UI Bold
FONT_TEXT = _load_font("segoeui", TEXT_SIZE)            # Segoe UI
FONT_BOLD = _load_font("segoeuib", TEXT_SIZE)           # Segoe UI Bold
FONT_CODE = _load_font("consola", CODE_SIZE)            # Consolas (monospace)
FONT_SMALL = _load_font("segoeui", SMALL_SIZE)          # Small text


# ── Text wrapping helpers ─────────────────────────────────────────────────────

def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Word-wrap text to fit within max_width pixels."""
    words = text.split(" ")
    lines = []
    current_line = ""

    for word in words:
        test_line = f"{current_line} {word}".strip()
        bbox = font.getbbox(test_line)
        line_width = bbox[2] - bbox[0]
        if line_width <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    
    return lines if lines else [""]


def _get_line_height(font: ImageFont.FreeTypeFont) -> int:
    """Get the height of a line of text."""
    bbox = font.getbbox("Ag|y")
    return int((bbox[3] - bbox[1]) * 1.4)


# ── Main rendering ────────────────────────────────────────────────────────────

def render_answer_image(analysis_text: str, window_title: str = "", app_name: str = "") -> list[str]:
    """Render the LLM analysis as large-font image(s).
    
    Args:
        analysis_text: The raw markdown analysis from the LLM
        window_title: Active window title (for header)
        app_name: Active app name (for header)
    
    Returns:
        List of image file paths (one per page)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Parse the markdown into drawable elements
    elements = _parse_markdown(analysis_text)
    
    # Add header
    header_elements = []
    if window_title or app_name:
        header_elements.append(("heading", f"🖥️ {app_name or 'Screen Agent'}"))
        if window_title:
            header_elements.append(("text", f"📋 {window_title[:60]}"))
        header_elements.append(("divider", ""))
    
    elements = header_elements + elements
    
    # First pass: calculate total height
    y_cursor = PADDING
    element_positions = []
    
    for elem_type, content in elements:
        elem_height = _calculate_element_height(elem_type, content)
        element_positions.append((elem_type, content, y_cursor, elem_height))
        y_cursor += elem_height
    
    total_height = y_cursor + PADDING
    
    # Split into pages if too tall
    pages = _split_into_pages(element_positions, total_height)
    
    # Render each page
    image_paths = []
    for page_idx, page_elements in enumerate(pages):
        page_height = sum(h for _, _, _, h in page_elements) + 2 * PADDING
        page_height = max(page_height, 400)  # minimum height
        
        img = Image.new("RGB", (IMG_WIDTH, page_height), BG_COLOR)
        draw = ImageDraw.Draw(img)
        
        y = PADDING
        for elem_type, content, _, elem_height in page_elements:
            y = _draw_element(draw, elem_type, content, y)
        
        # Save
        path = str(OUTPUT_DIR / f"answer_{page_idx}.jpg")
        img.save(path, "JPEG", quality=90)
        image_paths.append(path)
    
    return image_paths


def _parse_markdown(text: str) -> list[tuple[str, str]]:
    """Parse markdown text into a list of (type, content) elements.
    
    Types: heading, text, bold_text, code_block, bullet, divider, blank
    """
    elements = []
    lines = text.split("\n")
    i = 0
    
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        
        # Code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if code_lines:
                elements.append(("code_block", "\n".join(code_lines)))
            continue
        
        # Heading
        heading_match = re.match(r'^(#{1,4})\s+(.*)', stripped)
        if heading_match:
            elements.append(("divider", ""))
            elements.append(("heading", heading_match.group(2)))
            i += 1
            continue
        
        # Bullet point
        bullet_match = re.match(r'^\s*[\*\-]\s+(.*)', stripped)
        if bullet_match:
            elements.append(("bullet", bullet_match.group(1)))
            i += 1
            continue
        
        # Numbered list
        num_match = re.match(r'^\s*\d+[\.\)]\s+(.*)', stripped)
        if num_match:
            elements.append(("bullet", stripped))
            i += 1
            continue
        
        # Blank line
        if not stripped:
            elements.append(("blank", ""))
            i += 1
            continue
        
        # Regular text (check for bold fragments)
        if "**" in stripped:
            elements.append(("bold_text", stripped))
        else:
            elements.append(("text", stripped))
        
        i += 1
    
    return elements


def _calculate_element_height(elem_type: str, content: str) -> int:
    """Calculate the pixel height of an element."""
    if elem_type == "blank":
        return 15
    elif elem_type == "divider":
        return 25
    elif elem_type == "heading":
        lines = _wrap_text(content, FONT_HEADING, TEXT_AREA_WIDTH - 20)
        return len(lines) * _get_line_height(FONT_HEADING) + 15
    elif elem_type == "code_block":
        code_lines = content.split("\n")
        wrapped_count = 0
        for cl in code_lines:
            wrapped = _wrap_text(cl if cl.strip() else " ", FONT_CODE, TEXT_AREA_WIDTH - 40)
            wrapped_count += len(wrapped)
        return wrapped_count * _get_line_height(FONT_CODE) + 30  # padding
    elif elem_type == "bullet":
        clean = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        clean = re.sub(r'`(.+?)`', r'\1', clean)
        lines = _wrap_text(clean, FONT_TEXT, TEXT_AREA_WIDTH - 50)
        return len(lines) * _get_line_height(FONT_TEXT) + 5
    else:  # text, bold_text
        font = FONT_BOLD if elem_type == "bold_text" else FONT_TEXT
        clean = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        lines = _wrap_text(clean, font, TEXT_AREA_WIDTH)
        return len(lines) * _get_line_height(font) + 5


def _split_into_pages(elements: list, total_height: int) -> list[list]:
    """Split elements into pages of MAX_PAGE_HEIGHT."""
    if total_height <= MAX_PAGE_HEIGHT:
        return [elements]
    
    pages = []
    current_page = []
    current_height = PADDING
    
    for elem in elements:
        elem_type, content, y, h = elem
        if current_height + h > MAX_PAGE_HEIGHT - PADDING and current_page:
            pages.append(current_page)
            current_page = []
            current_height = PADDING
        current_page.append(elem)
        current_height += h
    
    if current_page:
        pages.append(current_page)
    
    return pages


def _draw_element(draw: ImageDraw.Draw, elem_type: str, content: str, y: int) -> int:
    """Draw a single element and return the new y position."""
    
    if elem_type == "blank":
        return y + 15
    
    elif elem_type == "divider":
        draw.line([(PADDING, y + 12), (IMG_WIDTH - PADDING, y + 12)], fill=DIVIDER_COLOR, width=2)
        return y + 25
    
    elif elem_type == "heading":
        lines = _wrap_text(content, FONT_HEADING, TEXT_AREA_WIDTH - 20)
        lh = _get_line_height(FONT_HEADING)
        # Draw accent bar
        draw.rectangle([(PADDING, y), (PADDING + 5, y + len(lines) * lh)], fill=ACCENT_COLOR)
        for line in lines:
            draw.text((PADDING + 15, y), line, font=FONT_HEADING, fill=HEADING_COLOR)
            y += lh
        return y + 15
    
    elif elem_type == "code_block":
        code_lines = content.split("\n")
        all_wrapped = []
        for cl in code_lines:
            wrapped = _wrap_text(cl if cl.strip() else " ", FONT_CODE, TEXT_AREA_WIDTH - 40)
            all_wrapped.extend(wrapped)
        
        lh = _get_line_height(FONT_CODE)
        block_height = len(all_wrapped) * lh + 20
        
        # Draw code background
        draw.rounded_rectangle(
            [(PADDING, y), (IMG_WIDTH - PADDING, y + block_height)],
            radius=10,
            fill=CODE_BG_COLOR,
        )
        
        y += 10
        for line in all_wrapped:
            draw.text((PADDING + 20, y), line, font=FONT_CODE, fill=CODE_TEXT_COLOR)
            y += lh
        return y + 20
    
    elif elem_type == "bullet":
        clean = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        clean = re.sub(r'`(.+?)`', r'\1', clean)
        lines = _wrap_text(clean, FONT_BOLD, TEXT_AREA_WIDTH - 50)
        lh = _get_line_height(FONT_BOLD)
        # Draw bullet dot
        draw.ellipse([(PADDING + 5, y + 12), (PADDING + 17, y + 24)], fill=BULLET_COLOR)
        for idx, line in enumerate(lines):
            x_offset = PADDING + 30 if idx == 0 else PADDING + 30
            draw.text((x_offset, y), line, font=FONT_BOLD, fill=BOLD_COLOR)
            y += lh
        return y + 5
    
    elif elem_type == "bold_text":
        clean = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        lines = _wrap_text(clean, FONT_BOLD, TEXT_AREA_WIDTH)
        lh = _get_line_height(FONT_BOLD)
        for line in lines:
            draw.text((PADDING, y), line, font=FONT_BOLD, fill=BOLD_COLOR)
            y += lh
        return y + 5
    
    else:  # text
        clean = re.sub(r'`(.+?)`', r'\1', content)
        lines = _wrap_text(clean, FONT_TEXT, TEXT_AREA_WIDTH)
        lh = _get_line_height(FONT_TEXT)
        for line in lines:
            draw.text((PADDING, y), line, font=FONT_TEXT, fill=TEXT_COLOR)
            y += lh
        return y + 5


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_md = """### Implementation

Here's a Python implementation of a stack using a single queue:

```python
from collections import deque

class Stack:
    def __init__(self):
        self.queue = deque()

    def push(self, x):
        self.queue.append(x)

    def pop(self):
        for _ in range(len(self.queue) - 1):
            self.queue.append(self.queue.popleft())
        return self.queue.popleft()
```

### Time Complexity

* **push(x)**: O(1)
* **pop()**: O(n)
* **is_empty()**: O(1)

### Explanation

The `push` operation simply adds to the queue.
The `pop` operation rotates all elements except the last one.
"""
    paths = render_answer_image(test_md, "Q1 Implement Stack", "Notepad.exe")
    for p in paths:
        size = os.path.getsize(p) / 1024
        print(f"Saved: {p} ({size:.0f} KB)")
