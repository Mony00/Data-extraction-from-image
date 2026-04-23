from typing import Tuple, Union

import cv2
import numpy as np
import pytesseract
import json
import os
import math
import re
 
 
def detect_elipses(image: str) -> list:
    """Function to detect all the ellipses in the image and return their coordinates """
    img = cv2.imread(image)
    out = img.copy()
    t_upper = 150
    t_lower = 50
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(gray, t_lower, t_upper)
    blur_gray = cv2.blur(edge,(3,4))
    c, h = cv2.findContours(blur_gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    ellipse_list = []
    for cnt in c:
        if len(cnt) > 5 and len(cnt) < 600:
            area = cv2.contourArea(cnt)
            if area > 400 and area < 52000:
                elips = cv2.fitEllipseAMS(cnt)
                (x, y), (h,w), angle = elips
                if h < 100 and h > 40 and angle < 91 and angle > 80 and w> 200:
                    cv2.ellipse(out, ((x, y), (h+9,w+9), angle), (255, 255, 255), -1)
                    ellipse_list.append(elips)
    sorted_ellipses = sorted(ellipse_list, key=lambda e: (e[0][1], e[0][0]), reverse=False)
    cv2.imwrite("output/1.detected_ellipses.png", out)
    return sorted_ellipses, img, out
 
def find_color_of_ellipse(roi: str) -> str:
    """Find the color of the ellipse by calculating the average color in the region of interest (ROI)"""
    avg_color_per_row = np.average(roi, axis=0)
    avg_color = np.average(avg_color_per_row, axis=0)
    B, G, R = avg_color
    if B < 50 and G > 200 and R > 200:
        return "Yellow"
    elif R>200 and G < 50 and B < 50:
        return "Red"
    elif G > 200 and R < 50 and B < 50:
        return "Green"
    else:
        return "White"
 
def map_text_with_elipse(elipses: list, original_image: str, json_path: str):
    """Add ellipse information and the corresponging line information that represents the signal 
    strength and the bond between ellipses to the json file"""
   
    level = 0
    previous_y = -float('inf')
    for ellipse in elipses:
        (x, y), (h, w), angle = ellipse
        x ,y ,w, h, angle = int(x), int(y), int(w//2), int(h//2), int(angle)
        x1, y1 = x - w , y - h 
        x2, y2 = x + w , y + h
        ROI = original_image[y1:y2, x1:x2]
        text = extract_text_from_ROI_image(ROI)
        color = find_color_of_ellipse(ROI)

        if len(text) <= 1:
            level = 0
        elif previous_y < y:
            level += 1
            previous_y = y

        content_data = add_content_to_dictionary(text, color, level)
        coordinates_data = add_coordinates_to_dictionary(x, y, h, w, angle)
 
        if content_data and coordinates_data:
            elips_data = combine_content_coordinates(content_data, coordinates_data)
            save_to_json(elips_data, json_path)

 
 
def extract_text_from_ROI_image(image: str) -> list:
    """Extract text from the region of interest (ROI) image using OCR/pytesseract"""
    im_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    im_rgb = cv2.resize(im_rgb, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    # cv2.imwrite('output/resized_image.png', im_rgb)
    # Convert to HSV and extract Value (brightness) channel - text is darker
    hsv = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2HSV)
    v_channel = hsv[:, :, 2]
    # Invert (for black text on white background)
    v_inv = 255 - v_channel
    # Apply threshold
    _, final_image = cv2.threshold(v_inv, 100, 255, cv2.THRESH_BINARY)
    # cv2.imwrite('output/black_white_only.png', final_image)
     #  mask out ellipse border
    h, w = final_image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # draw filled white ellipse in center, with padding to exclude border
    padding = 13  # adjust this to cut more/less border
    cv2.ellipse(mask,
                (w//2, h//2),           # center
                (w//2 - padding, h//2 - padding),  # axes with padding
                0, 0, 360, 255, -1)     # filled white
    # apply mask — border becomes black
    final_image = cv2.bitwise_and(final_image, final_image, mask=mask)
    # cv2.imwrite('output/masked_image.png', final_image)
    # --oem = OCR Engine Mode, find more info in the page segmentation modes.txt
    text = pytesseract.image_to_string(final_image, lang='eng', config='--oem 3 --psm 6 --dpi 300')
    text = text.splitlines()
    # Clean up common OCR misreads
    text = [_clean_ocr_output(line) for line in text]
    # clean empty lines
    lines_cleaned = [line for line in text if line]
    return lines_cleaned
 
 
def _clean_ocr_output(line: str) -> str:
    """Fix common OCR misreads (e.g., ¢ -> C, © -> O)"""
    # Currency/special chars that are likely to be hex digits or letters
    misreads = {
        '¢': 'C',  # cents symbol -> C
        '€': 'E',  # euro -> E
        '©': 'O',  # copyright -> O
        '®': 'R',  # registered -> R
        '™': 'M',  # trademark -> M
        '°': 'O',  # degree -> O
        '§': 'S',  # section -> S
        '¶': 'P',  # pilcrow -> P
    }
    for bad, good in misreads.items():
        line = line.replace(bad, good)
    return line


def clear_mac_address(mac: str) -> str:
    """Clean up the MAC address string by removing unwanted characters and formatting it consistently"""
    # Remove common separators and whitespace
    cleaned = re.sub(r'[^0-9a-fA-F]', '', mac)
    # Ensure it's uppercase and formatted as XX:XX:XX:XX:XX:XX
    cleaned = cleaned.upper()
    if len(cleaned) == 12:
        mac = ':'.join(cleaned[i:i+2] for i in range(0, 12, 2))
        return mac
    else:
        return cleaned  # Return as is if it doesn't have 12 hex digits


def _from_O_0(line: str) -> str:
    line = line.replace('O', '0')
    return line.upper()

def format_rf_id(rf_id: str) -> str:
    """Format RF ID to be as the one found in the console"""
    rf_id = rf_id.replace(" ", "")
    return _from_O_0(rf_id)
 
 
def add_content_to_dictionary(list_of_ap_info, color: str, level: int) -> dict:
    """Add the AP information to the dictionary that will be saved in the json file"""
    # print(f"list_of_ap_info = {list_of_ap_info}")
    if len(list_of_ap_info) == 1:
        return {"rf_id" : format_rf_id(list_of_ap_info[0]),
                "color": color}
    elif len(list_of_ap_info) ==3 and list_of_ap_info[0].lower() == "unknown":
        return {
            "mac": "",
            "sync_state": list_of_ap_info[0],
            "rf_id": format_rf_id(list_of_ap_info[1]),
            "async": list_of_ap_info[2],
            "color": color,
            "sync_level": level,
            "parent": None,
            "signal_db": "-128 dBm",
        }
    else:
        return {
            "mac": clear_mac_address(list_of_ap_info[0]),
            "sync_state": list_of_ap_info[1],
            "rf_id": format_rf_id(list_of_ap_info[2]),
            "async": list_of_ap_info[3],
            "color": color,
            "sync_level": level,
            "parent": None,
            "signal_db": "-128 dBm",
        }

 
def add_coordinates_to_dictionary(x: int, y: int, h: int, w: int, angle: int) -> dict:
    return {
        "x": x,
        "y": y,
        "height": h,
        "width": w,
        "angle": angle
    }
 
def combine_content_coordinates(content: dict, coordinates: dict) -> dict:
    return {
        "coordinates": coordinates,
        "content": content 
    }
 
 
def save_to_json(data: dict, file_path: str):
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            existent_data = json.load(f)
    else:
        existent_data = {
            "Otas_from_web": {
                "count": 0,
                "devices": []
            }
        }
    # append new devices and update count
    existent_data["Otas_from_web"]["devices"].append(data)
    existent_data["Otas_from_web"]["count"] = len(
        existent_data["Otas_from_web"]["devices"]
    )
    with open(file_path, 'w') as f:
        json.dump(existent_data, f, indent=4)


def angle_diff(a1: float, a2: float) -> float:
    """Smallest angle between 2 angles"""
    diff = abs(a1-a2)%180
    return min(diff, 180 - diff)


def point_to_line_dist(point: tuple, line_start: tuple, line_end: tuple) -> float:
    """Perpendicular distance from point to infinite line."""
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end
    num = abs((y2-y1)*x0 - (x2-x1)*y0 + x2*y1 - y2*x1)
    den = math.hypot(y2-y1, x2-x1)
    return num / den 


def segments_overlap_longitudinally(s1: tuple, s2: tuple, gap_thresh: float = 50) -> bool:
    """Check if the projections of two segments on their main axis overlap within a gap threshold."""
    x1, y1, x2, y2 = s1[0], s1[1], s1[2], s1[3]
    axis = np.array([x2 - x1, y2 - y1], dtype=float)
    length = np.linalg.norm(axis)
    if length == 0:
        return False
    axis /= length

    origin = np.array([x1, y1], dtype=float)
    p1 = np.dot(np.array([s1[0], s1[1]]) - origin, axis)
    p2 = np.dot(np.array([s1[2], s1[3]]) - origin, axis)
    p3 = np.dot(np.array([s2[0], s2[1]]) - origin, axis)
    p4 = np.dot(np.array([s2[2], s2[3]]) - origin, axis)

    seg1_min, seg1_max = min(p1, p2), max(p1, p2)
    seg2_min, seg2_max = min(p3, p4), max(p3, p4)

    gap = max(0, max(seg1_min, seg2_min) - min(seg1_max, seg2_max))
    return gap < gap_thresh


def find_segments(lines: list) -> list:
    if lines is None:
        return []
    
    segments = []
    for l in lines:
        x1,y1,x2,y2 = l[0]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) %180
        length = math.hypot(x2 - x1, y2 - y1)
        segments.append((x1, y1, x2, y2, cx, cy, angle, length))

    return segments

def find_clusters(segments: list, angle_tresh: float = 10, dist_tresh: float = 15) -> list:
    # group by similar angles
    used = [False]*len(segments)
    angle_clusters = [] 

    for i, seg in enumerate(segments):
        if used[i]:
            continue

        cluster = [i]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, other in enumerate(segments):
                if used[j]:
                    continue

                # check for any segment already in the cluster
                for k in cluster:
                    ref = segments[k]
                    if (angle_diff(seg[6], other[6]) < angle_tresh 
                        and point_to_line_dist((other[4], other[5]), (ref[0], ref[1]), (ref[2], ref[3])) < dist_tresh
                        and segments_overlap_longitudinally(ref, other, gap_thresh=50)):
                        # check if spatially close
                        cluster.append(j)
                        used[j] = True
                        changed = True
                        break # no need to check other segments in cluster if we already matched this one

        angle_clusters.append(cluster)
    return angle_clusters


def merge_lines(angle_clusters: list, segments: list) -> list:
    # merge clusters into one segment
    merged = []
    for cluster in angle_clusters:
        seg = [segments[i] for i in cluster]

        # find the 2 end point
        points = []
        for s in seg:
            points.append((s[0], s[1]))
            points.append((s[2], s[3]))

        pts = np.array(points)
        # PCA to find the main exit
        mean = pts.mean(axis = 0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered)
        axis = vt[0] # principal direction

        # project points to axis
        projection = centered @ axis
        idx_min = np.argmin(projection)
        idx_max = np.argmax(projection)

        p1 = pts[idx_min]
        p2 = pts[idx_max]
        merged.append((int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1])))

    return merged

def detect_lines(image: str) -> list:
    """Detect lines in the image that represent the signal strength and the bond between ellipses"""
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # green arrows
    lower_green = np.array([40,80,80])
    upper_green = np.array([90,255,255])
    mask_green = cv2.inRange(hsv_image, lower_green, upper_green)

    # red arrows
    lower_red1 = np.array([0,80,80])
    upper_red1 = np.array([10,255,255])
    lower_red2 = np.array([170,80,80])
    upper_red2 = np.array([180,255,255])
    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv_image, lower_red1, upper_red1),
        cv2.inRange(hsv_image, lower_red2, upper_red2)
    )

    mask_lines = cv2.bitwise_or(mask_green, mask_red)

    lines = cv2.HoughLinesP(
        mask_lines,
        1,
        np.pi/180,
        threshold=20,
        minLineLength=30,
        maxLineGap=30
    )
    segments = find_segments(lines)
    angle_clusters = find_clusters(segments)
    merged_lines = merge_lines(angle_clusters, segments)
    sorted_by_y1_x1_lines = sorted(merged_lines, key=lambda l: (l[1], l[0]))
    return sorted_by_y1_x1_lines


def find_line_color(line: tuple, image: str) -> Tuple[str, tuple[float,float ,float ,float]] | str:
    """Find the color of the line by calculating the average color in the region of interest (ROI)"""
    x1, y1, x2, y2 = line
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.line(mask, (x1, y1), (x2, y2), 255, 2)  # thicker line for better color capture
    mean_color = cv2.mean(image, mask=mask)[:3]  # BGR format
    R, G, B = mean_color[2], mean_color[1], mean_color[0]  # convert to RGB
    if G > R and G > B:
        return "Green"
    elif R > G and R > B:
        return "Red"
    else:
        return "Unknown", mean_color
    

def find_signal_strength(line: tuple, image: str, padding: int = 80) -> Union[str, None]:
    """Extract signal strength information from the region in the right of the line, looking for
      text like '-51 dBm'"""
    # find middle of line
    x1, y1, x2, y2 = line
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2
     # crop region to the RIGHT of the midpoint
    h, w = image.shape[:2]
    crop_x1 = mx
    crop_y1 = max(0, my - padding)
    crop_x2 = min(w, mx + padding * 2)  # wider to the right
    crop_y2 = min(h, my + padding)

    crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    # cv2.imwrite("output/4.signal_strength_ROI.png", crop)
    results = extract_text_from_ROI_image(crop)
    for text in results:
        match = re.search(r'-?\d+\s*dBm', text, re.IGNORECASE)
        if match:
            value = match.group()  # extract just the matched part e.g. "51 dBm" or "-51 dBm"
            if not value.startswith('-'):
                value = '-' + value  # add minus if missing
            return value.strip()

    return None


def find_parent_child_connection(data: dict, lines: list, image) -> list:
    """Find the parent-child connection between the devices based on the lines detected in the image
      and the coordinates of the ellipses, the extension of the lines has to be near the center of the
      ellipse"""
    result =[]
    for line in lines:
        x1, y1, x2, y2 = line
        parent = None
        child = None
        parent_dist = float('inf')
        child_dist = float('inf')
        
        color = find_line_color(line, image)
        signal = find_signal_strength(line, image)

        line_length = math.hypot(x2 - x1, y2 - y1)

        if line_length < 120:
            max_distance = 75
        elif line_length < 220:
            max_distance = 110
        else:
            max_distance = 160

        for device in data["Otas_from_web"]["devices"]:
            x = device["coordinates"]["x"]
            y = device["coordinates"]["y"]
            d1 = math.hypot(x1 - x, y1 - y)
            d2 = math.hypot(x2 - x, y2 - y)

            if d1 < parent_dist and d1 < max_distance:
                parent_dist = d1
                parent_id = device["content"]["rf_id"]
                parent = (parent_id, y)

            if d2 < child_dist and d2 < max_distance:
                child_dist = d2
                child = (device["content"]["rf_id"], y)

        if parent and child:
            if parent[1] > child[1]:  # parent has bigger y = lower on screen = wrong
                parent, child = child, parent

        result.append({
            "parent": parent,
            "child": child,
            "line": line,
            "line_color": color,
            "signal_db": signal
        })

    return result

def append_line_information_to_ap(data: dict, parent_child_relations: list, json_path: str) -> dict: 
    """dump the line related information to the json file"""
    for relation in parent_child_relations:
        parent_id = relation["parent"][0] if relation["parent"] else None
        child_id = relation["child"][0] if relation["child"] else None
        line_color = relation["line_color"] if relation["line_color"] else None
        signal = relation["signal_db"] if relation["signal_db"] else None
        for device in data["Otas_from_web"]["devices"]:
            if device["content"]["rf_id"] == child_id :
                device["content"]["parent"] = parent_id
                device["content"]["signal_arrow_color"] = line_color
                device["content"]["signal_db"] = signal
                break

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)

    return data


def map_line_information_with_ap(image: str, json_path: str) -> dict:
    """Open the json, read the json and dump a newly created json with the line information added to the
      corresponding AP information based on the parent-child connection"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    lines = detect_lines(image)
    result = find_parent_child_connection(data, lines, image)
    return append_line_information_to_ap(data, result, json_path)


def clean_up_json(json_path: str):
    #start fresh, delete the Json from the output folder if exists so no previous data will be mixed
    if os.path.exists(json_path):
        os.remove(json_path)


def extract_otas_data_from_image(image: str, json_path: str = "output/otas_tree/extracted_otas_data.json") -> dict:
    clean_up_json(json_path)
    elipses, original_image, image_copy = detect_elipses(image)
    map_text_with_elipse(elipses, original_image, json_path)
    return map_line_information_with_ap(image_copy, json_path)


if __name__ == "__main__":
    data = extract_otas_data_from_image("Otas Tree Image.png")
    print("final extracted data: ", data)
    
    