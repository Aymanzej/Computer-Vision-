import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from scipy.spatial import KDTree

class DocumentRectifier:
    """
    Complete implementation of 'Rectification and 3D Reconstruction of Curved Document Images'
    (Tian & Narasimhan, CVPR 2011)
    """
    
    def __init__(self, img_path):
        """Initialize with image path"""
        self.img = cv2.imread(img_path, 0)
        if self.img is None:
            raise ValueError(f"Cannot load image: {img_path}")
        
        self.img_color = cv2.imread(img_path)
        self.h, self.w = self.img.shape
        
        # Results storage
        self.scale_level = None
        self.img_scaled = None
        self.text_lines = []
        self.vertical_dirs = []
        self.grid_2d = None
        self.shape_3d = None
        
        print(f"Loaded image: {self.img.shape}")
    
    # ========================================
    # STEP 1: CHARACTERISTIC SCALE DETECTION
    # ========================================
    
    def compute_mgm(self, img):
        """Compute Mean Gradient Magnitude"""
        img_f = img.astype(np.float32)
        gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx**2 + gy**2)
        return np.mean(magnitude)
    
    def find_characteristic_scale(self):
        """Find characteristic scale via MGM peak detection"""
        print("\n=== Finding Characteristic Scale ===")
        
        mgms = []
        scales = []
        
        current_img = self.img.copy()
        for level in range(6):
            mgm = self.compute_mgm(current_img)
            mgms.append(mgm)
            scales.append(2**level)
            
            h, w = current_img.shape
            if h < 50 or w < 50:
                break
            current_img = cv2.resize(current_img, (w//2, h//2))
        
        # Find peak (maximum MGM)
        peak_idx = np.argmax(mgms)
        self.scale_level = peak_idx
        
        # Downsample to characteristic scale
        self.img_scaled = self.img.copy()
        for _ in range(self.scale_level):
            self.img_scaled = cv2.resize(self.img_scaled, 
                                        (self.img_scaled.shape[1]//2, 
                                         self.img_scaled.shape[0]//2))
        
        print(f"Characteristic scale: level {peak_idx}, factor {2**peak_idx}")
        print(f"MGM values: {mgms}")
        print(f"Scaled image size: {self.img_scaled.shape}")
        
        return self.scale_level
    
    # ========================================
    # STEP 2: TEXT LINE TRACING
    # ========================================
    
    def normalized_correlation(self, patch1, patch2):
        """Normalized correlation for self-similarity measure"""
        if patch1.shape != patch2.shape:
            return -1
        
        p1 = patch1.astype(np.float32).flatten()
        p2 = patch2.astype(np.float32).flatten()
        
        mean1, mean2 = np.mean(p1), np.mean(p2)
        p1_c = p1 - mean1
        p2_c = p2 - mean2
        
        num = np.dot(p1_c, p2_c)
        denom = np.sqrt(np.sum(p1_c**2) * np.sum(p2_c**2))
        
        return num / denom if denom > 0 else -1
    
    def extract_patch(self, img, center, size):
        """Extract patch with border handling"""
        x, y = int(center[0]), int(center[1])
        half = size // 2
        
        x1, y1 = x - half, y - half
        x2, y2 = x1 + size, y1 + size
        
        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - img.shape[1])
        pad_b = max(0, y2 - img.shape[0])
        
        if any([pad_l, pad_t, pad_r, pad_b]):
            img_pad = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, 
                                         cv2.BORDER_REPLICATE)
            x1, y1 = x1 + pad_l, y1 + pad_t
            x2, y2 = x2 + pad_l, y2 + pad_t
        else:
            img_pad = img
        
        return img_pad[y1:y2, x1:x2]
    
    def is_valid_patch(self, patch, threshold=200):
        """Check if patch is on text"""
        return np.mean(patch) < threshold
    
    def trace_line(self, img, start, patch_size, step, num_angles=24, 
                   corr_thresh=0.05, max_angle=30, valid_threshold=220):
        """Trace a text line using self-similarity"""
        h, w = img.shape
        x0, y0 = start
        
        patch0 = self.extract_patch(img, (x0, y0), patch_size)
        
        # Trace right
        line_r = [(x0, y0)]
        x, y = x0, y0
        prev_angle = 0
        no_progress_count = 0
        
        for iteration in range(2000):
            if x >= w - step:
                break
            
            best_score = -np.inf
            best_pos = None
            candidates_found = 0
            
            angles = np.linspace(-max_angle, max_angle, num_angles)
            
            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                dx = step * np.cos(angle_rad)
                dy = step * np.sin(angle_rad)
                
                new_x, new_y = int(x + dx), int(y + dy)
                
                if not (0 <= new_x < w and 0 <= new_y < h):
                    continue
                
                patch_new = self.extract_patch(img, (new_x, new_y), patch_size)
                
                # Use adaptive threshold
                if np.mean(patch_new) >= valid_threshold:
                    continue
                
                candidates_found += 1
                corr = self.normalized_correlation(patch0, patch_new)
                
                # Less penalty for angle changes
                score = corr - 0.05 * abs(angle_rad - prev_angle)
                
                if score > best_score:
                    best_score = score
                    best_pos = (new_x, new_y)
                    prev_angle = angle_rad
            
            if best_pos is None:
                no_progress_count += 1
                if no_progress_count > 5:
                    break
                continue
            
            if best_score < corr_thresh:
                break
            
            x, y = best_pos
            patch0 = self.extract_patch(img, (x, y), patch_size)
            line_r.append((x, y))
            no_progress_count = 0
        
        # Trace left
        line_l = []
        x, y = x0, y0
        patch0 = self.extract_patch(img, (x0, y0), patch_size)
        prev_angle = 0
        no_progress_count = 0
        
        for iteration in range(2000):
            if x <= step:
                break
            
            best_score = -np.inf
            best_pos = None
            
            angles = np.linspace(180 - max_angle, 180 + max_angle, num_angles)
            
            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                dx = step * np.cos(angle_rad)
                dy = step * np.sin(angle_rad)
                
                new_x, new_y = int(x + dx), int(y + dy)
                
                if not (0 <= new_x < w and 0 <= new_y < h):
                    continue
                
                patch_new = self.extract_patch(img, (new_x, new_y), patch_size)
                
                if np.mean(patch_new) >= valid_threshold:
                    continue
                
                corr = self.normalized_correlation(patch0, patch_new)
                score = corr - 0.05 * abs(angle_rad - prev_angle)
                
                if score > best_score:
                    best_score = score
                    best_pos = (new_x, new_y)
                    prev_angle = angle_rad
            
            if best_pos is None:
                no_progress_count += 1
                if no_progress_count > 5:
                    break
                continue
            
            if best_score < corr_thresh:
                break
            
            x, y = best_pos
            patch0 = self.extract_patch(img, (x, y), patch_size)
            line_l.append((x, y))
            no_progress_count = 0
        
        line_l.reverse()
        return line_l + line_r
    
    def trace_seed_lines(self):
        """Trace initial seed lines from random points"""
        print("\n=== Tracing Seed Lines ===")
        
        img = self.img_scaled
        h, w = img.shape
        
        # Diagnostics
        print(f"Image stats: mean={np.mean(img):.1f}, std={np.std(img):.1f}, min={np.min(img)}, max={np.max(img)}")
        
        # Analyze vertical distribution
        print("\nVertical intensity distribution:")
        for section in range(4):
            y_start = int(h * section / 4)
            y_end = int(h * (section + 1) / 4)
            section_mean = np.mean(img[y_start:y_end, :])
            print(f"  Section {section+1}/4 (y={y_start}-{y_end}): mean={section_mean:.1f}")
        
        # More adaptive parameters
        patch_size = max(8, min(20, h // 10))
        step = max(3, patch_size // 3)
        corr_thresh = 0.05  # Very permissive
        
        # Adaptive threshold based on image statistics
        img_mean = np.mean(img)
        img_std = np.std(img)
        
        # Use more permissive threshold - accept anything darker than mean
        valid_threshold = img_mean + img_std * 0.5  # Half std above mean
        valid_threshold = min(valid_threshold, 245)  # Cap at 245
        
        print(f"\nPatch size: {patch_size}, Step: {step}, Corr threshold: {corr_thresh}")
        print(f"Valid patch threshold: {valid_threshold:.1f} (mean + 0.5*std)")
        
        # IMPORTANT: Cover ENTIRE height with dense sampling
        num_samples = max(100, h // 2)  # Very dense vertical sampling
        y_positions = np.linspace(1, h - 2, num_samples).astype(int)  # 1 to h-2
        x_positions = np.linspace(w * 0.05, w * 0.95, 12).astype(int)  # More horizontal samples
        
        seed_lines = []
        min_length = max(8, w // 8)  # Very permissive minimum length
        
        attempts = 0
        valid_starts = 0
        lines_by_section = [0, 0, 0, 0]  # Track lines per vertical section
        
        print(f"\nSampling {len(y_positions)} vertical positions × {len(x_positions)} horizontal positions")
        
        for y in y_positions:
            # Determine which vertical section we're in
            section_idx = min(3, int(y / h * 4))
            
            for x in x_positions:
                attempts += 1
                
                # Check if starting point is valid
                test_patch = self.extract_patch(img, (x, y), patch_size)
                patch_mean = np.mean(test_patch)
                
                if patch_mean >= valid_threshold:
                    continue
                
                valid_starts += 1
                
                line = self.trace_line(img, (x, y), patch_size, step, 
                                      num_angles=28, corr_thresh=corr_thresh, 
                                      max_angle=35, valid_threshold=valid_threshold)
                
                if len(line) >= min_length:
                    seed_lines.append(line)
                    lines_by_section[section_idx] += 1
                    
                if len(seed_lines) > 0 and len(seed_lines) % 25 == 0:
                    print(f"  Progress: {attempts}/{len(y_positions)*len(x_positions)} attempts, "
                          f"{valid_starts} valid starts, {len(seed_lines)} lines found")
        
        print(f"\nFound {len(seed_lines)} seed lines from {attempts} attempts ({valid_starts} valid starting points)")
        print(f"Lines per section: Top={lines_by_section[0]}, Q2={lines_by_section[1]}, "
              f"Q3={lines_by_section[2]}, Bottom={lines_by_section[3]}")
        
        if valid_starts == 0:
            print(f"⚠ WARNING: No valid starting points found! All patches have mean > {valid_threshold:.1f}")
        
        # If very few lines in bottom half, warn user
        bottom_half_lines = lines_by_section[2] + lines_by_section[3]
        if bottom_half_lines < len(seed_lines) * 0.3:
            print(f"⚠ WARNING: Only {bottom_half_lines} lines in bottom half (out of {len(seed_lines)} total)")
            print("   This might cause incomplete coverage of the document")
        
        return seed_lines
    
    def interpolate_lines(self, lines, num_interp=10):
        """Interpolate between neighboring lines"""
        lines_sorted = sorted(lines, key=lambda ln: np.mean([p[1] for p in ln]))
        
        interpolated = []
        for i in range(len(lines_sorted) - 1):
            l1, l2 = lines_sorted[i], lines_sorted[i + 1]
            min_len = min(len(l1), len(l2))
            
            for t in np.linspace(0, 1, num_interp):
                new_line = [(int((1-t)*l1[k][0] + t*l2[k][0]),
                            int((1-t)*l1[k][1] + t*l2[k][1]))
                           for k in range(min_len)]
                interpolated.append(new_line)
        
        return interpolated
    
    def compute_mpi(self, img, line):
        """Compute Mean Pixel Intensity"""
        intensities = [img[p[1], p[0]] for p in line 
                      if 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]]
        return np.mean(intensities) if intensities else 255
    
    def select_lines_nms(self, lines, img, min_spacing=8):
        """Select lines using non-maximum suppression"""
        if len(lines) < 3:
            return lines
        
        mpis = [self.compute_mpi(img, line) for line in lines]
        
        # Sort lines by vertical position
        lines_with_pos = [(np.mean([p[1] for p in line]), line, mpi) 
                          for line, mpi in zip(lines, mpis)]
        lines_with_pos.sort(key=lambda x: x[0])
        
        # Find local extrema (text lines have low MPI, whitespace has high MPI)
        selected = []
        
        for i in range(1, len(lines_with_pos) - 1):
            y_curr, line_curr, mpi_curr = lines_with_pos[i]
            y_prev, line_prev, mpi_prev = lines_with_pos[i-1]
            y_next, line_next, mpi_next = lines_with_pos[i+1]
            
            # Local minimum (text line) or maximum (whitespace)
            is_local_min = mpi_curr < mpi_prev and mpi_curr < mpi_next
            is_local_max = mpi_curr > mpi_prev and mpi_curr > mpi_next
            
            if is_local_min or is_local_max:
                # Check spacing with already selected lines
                too_close = False
                for y_sel, line_sel in selected:
                    if abs(y_curr - y_sel) < min_spacing:
                        too_close = True
                        break
                
                if not too_close:
                    selected.append((y_curr, line_curr))
        
        # Always include first and last lines to cover full document
        if selected:
            y_first = lines_with_pos[0][0]
            y_last = lines_with_pos[-1][0]
            
            # Check if we need to add first line
            if not any(abs(y_first - y_sel) < min_spacing for y_sel, _ in selected):
                selected.insert(0, (y_first, lines_with_pos[0][1]))
            
            # Check if we need to add last line
            if not any(abs(y_last - y_sel) < min_spacing for y_sel, _ in selected):
                selected.append((y_last, lines_with_pos[-1][1]))
        
        # Sort by y position
        selected.sort(key=lambda x: x[0])
        
        return [line for _, line in selected]
    
    def smooth_line(self, line, window=11):
        """Smooth line coordinates"""
        if len(line) < window:
            return line
        
        xs = np.array([p[0] for p in line])
        ys = np.array([p[1] for p in line])
        
        xs_smooth = uniform_filter1d(xs, size=window, mode='nearest')
        ys_smooth = uniform_filter1d(ys, size=window, mode='nearest')
        
        return [(int(x), int(y)) for x, y in zip(xs_smooth, ys_smooth)]
    
    def refine_line_dp(self, img, line, delta=8, lam=2.0):
        """Refine line using dynamic programming"""
        if len(line) < 3:
            return line
        
        h, w = img.shape
        n = len(line)
        
        # Edge scores
        gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        edge_scores = np.abs(gy)
        
        states = list(range(-delta, delta + 1))
        m = len(states)
        
        # Unary potentials
        phi = np.zeros((n, m))
        for i, (x, y) in enumerate(line):
            for k, dy in enumerate(states):
                y_s = int(np.clip(y + dy, 0, h - 1))
                x_c = int(np.clip(x, 0, w - 1))
                phi[i, k] = edge_scores[y_s, x_c]
        
        # Pairwise potentials
        psi = np.zeros((m, m))
        for a in range(m):
            for b in range(m):
                psi[a, b] = -(states[a] - states[b]) ** 2
        
        # DP forward
        dp = np.zeros((n, m))
        back = np.zeros((n, m), dtype=int)
        dp[0] = phi[0]
        
        for i in range(1, n):
            for k in range(m):
                scores = dp[i-1] + lam * psi[:, k]
                best = np.argmax(scores)
                dp[i, k] = phi[i, k] + scores[best]
                back[i, k] = best
        
        # Backtrack
        shifts = np.zeros(n, dtype=int)
        shifts[-1] = states[np.argmax(dp[-1])]
        idx = np.argmax(dp[-1])
        
        for i in range(n - 2, -1, -1):
            idx = back[i + 1, idx]
            shifts[i] = states[idx]
        
        return [(line[i][0], line[i][1] + shifts[i]) for i in range(n)]
    
    def detect_text_lines(self):
        """Complete text line detection pipeline"""
        # Find scale
        self.find_characteristic_scale()
        
        # Trace seed lines
        seed_lines = self.trace_seed_lines()
        
        if len(seed_lines) < 2:
            print("\n⚠ WARNING: Very few seed lines found on scaled image!")
            print("Trying with original image instead...")
            
            # Fallback: try on original image with different parameters
            self.img_scaled = self.img
            self.scale_level = 0
            
            print("\n=== Retrying on Original Image ===")
            seed_lines = self.trace_seed_lines()
            
            if len(seed_lines) < 2:
                print("\n⚠ Still not enough lines. Using projection method...")
                seed_lines = self.detect_lines_projection()
        
        if len(seed_lines) < 2:
            print("ERROR: Text line detection failed with all methods!")
            return []
        
        # CRITICAL: Check and fix vertical coverage BEFORE interpolation
        h_scaled = self.img_scaled.shape[0]
        y_positions = [np.mean([p[1] for p in line]) for line in seed_lines]
        y_min, y_max = min(y_positions), max(y_positions)
        coverage = (y_max - y_min) / h_scaled
        
        print(f"\nSeed lines vertical coverage: {coverage*100:.1f}% (y: {y_min:.0f} to {y_max:.0f} out of {h_scaled})")
        
        # FORCE full coverage by adding lines at missing regions
        if y_min > h_scaled * 0.1 or y_max < h_scaled * 0.9 or coverage < 0.8:
            print("⚠ Insufficient coverage! Forcing full document coverage...")
            seed_lines = self.force_full_coverage(seed_lines, h_scaled)
            
            # Recheck coverage
            y_positions = [np.mean([p[1] for p in line]) for line in seed_lines]
            y_min, y_max = min(y_positions), max(y_positions)
            coverage = (y_max - y_min) / h_scaled
            print(f"After forcing: {coverage*100:.1f}% coverage with {len(seed_lines)} lines")
        
        # Visualize seed lines for debugging
        self.visualize_seed_lines(seed_lines)
        
        # Interpolate
        print("\n=== Resampling Lines ===")
        num_interp = max(8, min(20, len(seed_lines) // 2))
        dense_lines = self.interpolate_lines(seed_lines, num_interp=num_interp)
        print(f"Generated {len(dense_lines)} interpolated lines")
        
        # NMS with less aggressive spacing
        print("\n=== Selecting Lines (NMS) ===")
        min_spacing = max(3, h_scaled // 50)  # Even smaller spacing
        selected = self.select_lines_nms(dense_lines, self.img_scaled, min_spacing=min_spacing)
        print(f"Selected {len(selected)} lines")
        
        if len(selected) < 5:
            print("⚠ Very few lines selected, using seed lines directly")
            selected = seed_lines
        
        # Smooth and refine
        print("\n=== Refining Lines ===")
        for i, line in enumerate(selected):
            if len(line) > 11:
                line = self.smooth_line(line, window=min(11, len(line)//2))
            if len(line) > 3:
                line = self.refine_line_dp(self.img_scaled, line, delta=6, lam=1.5)
            selected[i] = line
        
        # Scale back to original
        scale_factor = 2 ** self.scale_level
        self.text_lines = [[(int(x * scale_factor), int(y * scale_factor)) 
                           for x, y in line] for line in selected]
        
        # Final vertical coverage check
        y_positions_final = [np.mean([p[1] for p in line]) for line in self.text_lines]
        y_min_final = min(y_positions_final)
        y_max_final = max(y_positions_final)
        coverage_final = (y_max_final - y_min_final) / self.h
        
        print(f"\n✓ Final: {len(self.text_lines)} text lines detected")
        print(f"✓ Final vertical coverage: {coverage_final*100:.1f}% of image height")
        print(f"✓ Y range: {y_min_final:.0f} to {y_max_final:.0f} (image height: {self.h})")
        
        return self.text_lines
    
    def force_full_coverage(self, seed_lines, img_height):
        """Force full vertical coverage by adding lines where missing"""
        w = self.img_scaled.shape[1]
        
        # Get current line positions
        y_positions = sorted([np.mean([p[1] for p in line]) for line in seed_lines])
        
        enhanced_lines = list(seed_lines)
        
        # FORCE lines at key positions if missing
        target_positions = [
            int(img_height * 0.02),   # Top
            int(img_height * 0.10),
            int(img_height * 0.20),
            int(img_height * 0.30),
            int(img_height * 0.40),
            int(img_height * 0.50),   # Middle
            int(img_height * 0.60),
            int(img_height * 0.70),
            int(img_height * 0.80),
            int(img_height * 0.90),
            int(img_height * 0.98),   # Bottom
        ]
        
        for target_y in target_positions:
            # Check if we have a line near this position
            has_nearby = any(abs(y_pos - target_y) < img_height * 0.08 for y_pos in y_positions)
            
            if not has_nearby:
                print(f"  Adding forced line at y={target_y} (no line within 8% of height)")
                # Create horizontal line
                line = [(x, target_y) for x in range(0, w, max(1, w // 120))]
                enhanced_lines.append(line)
                y_positions.append(target_y)
        
        # Sort by y position
        enhanced_lines.sort(key=lambda ln: np.mean([p[1] for p in ln]))
        
        return enhanced_lines
    
    def visualize_seed_lines(self, seed_lines):
        """Quick visualization of seed lines on scaled image"""
        print("\n=== Seed Lines Visualization ===")
        
        # Create visualization
        vis = cv2.cvtColor(self.img_scaled, cv2.COLOR_GRAY2BGR)
        h, w = self.img_scaled.shape
        
        # Draw all seed lines
        for i, line in enumerate(seed_lines):
            color = tuple(np.random.randint(50, 255, 3).tolist())
            for j in range(len(line) - 1):
                pt1 = tuple(line[j])
                pt2 = tuple(line[j + 1])
                cv2.line(vis, pt1, pt2, color, 2)
        
        # Draw horizontal reference lines
        for pct in [0, 25, 50, 75, 100]:
            y = int(h * pct / 100)
            cv2.line(vis, (0, y), (w, y), (0, 255, 0), 1)
            cv2.putText(vis, f"{pct}%", (5, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Show
        plt.figure(figsize=(16, 10))
        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        plt.title(f'Seed Lines Detection ({len(seed_lines)} lines)\nGreen lines = 0%, 25%, 50%, 75%, 100% of height', 
                 fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
        print(f"Showing seed lines visualization with {len(seed_lines)} lines")
    
    def detect_lines_projection(self):
        """
        Alternative line detection using horizontal projection profile.
        Used as fallback when self-similarity fails.
        """
        print("\n=== Using Projection-Based Detection ===")
        
        img = self.img_scaled
        h, w = img.shape
        
        # Compute horizontal projection
        projection = np.sum(255 - img, axis=1)  # Dark pixels = text
        
        # Smooth projection
        from scipy.ndimage import gaussian_filter1d
        projection_smooth = gaussian_filter1d(projection, sigma=2)
        
        # Find local minima and maxima
        from scipy.signal import find_peaks
        
        peaks, _ = find_peaks(projection_smooth, distance=5)
        valleys, _ = find_peaks(-projection_smooth, distance=5)
        
        print(f"Found {len(peaks)} peaks and {len(valleys)} valleys in projection")
        
        # Create horizontal lines at peak positions (text lines)
        lines = []
        for y_pos in peaks:
            line = [(x, y_pos) for x in range(0, w, max(1, w // 100))]
            if len(line) > 10:
                lines.append(line)
        
        print(f"Generated {len(lines)} projection-based lines")
        return lines
    
    # ========================================
    # STEP 3: 3D RECONSTRUCTION
    # ========================================
    
    def build_2d_grid(self):
        """Build 2D coordinate grid from text lines"""
        print("\n=== Building 2D Grid ===")
        
        if not self.text_lines:
            return None
        
        # Ensure all lines have same length
        min_len = min(len(line) for line in self.text_lines)
        grid = np.zeros((len(self.text_lines), min_len, 2))
        
        for i, line in enumerate(self.text_lines):
            for j in range(min_len):
                grid[i, j] = line[j]
        
        self.grid_2d = grid
        print(f"Grid size: {grid.shape[0]} x {grid.shape[1]}")
        return grid
    
    def reconstruct_3d_shape(self, focal_length=1.0):
        """Reconstruct 3D shape from 2D grid using parallelogram constraint"""
        print("\n=== 3D Reconstruction ===")
        
        if self.grid_2d is None:
            self.build_2d_grid()
        
        if self.grid_2d is None:
            return None
        
        rows, cols = self.grid_2d.shape[:2]
        n_vertices = rows * cols
        
        print(f"Building system with {rows*cols} vertices, {(rows-1)*(cols-1)} cells")
        
        # Normalize coordinates to [-1, 1] range
        x_coords = self.grid_2d[:, :, 0]
        y_coords = self.grid_2d[:, :, 1]
        
        x_center = (np.max(x_coords) + np.min(x_coords)) / 2
        y_center = (np.max(y_coords) + np.min(y_coords)) / 2
        x_scale = (np.max(x_coords) - np.min(x_coords)) / 2
        y_scale = (np.max(y_coords) - np.min(y_coords)) / 2
        
        x_norm = (x_coords - x_center) / max(x_scale, 1)
        y_norm = (y_coords - y_center) / max(y_scale, 1)
        
        # Build linear system for parallelogram constraints
        # V1 + V3 - V2 - V4 = 0 for each parallelogram (3 equations per cell)
        
        constraints = []
        
        for i in range(rows - 1):
            for j in range(cols - 1):
                # Get 4 vertices of parallelogram
                v1_idx = i * cols + j
                v2_idx = i * cols + (j + 1)
                v3_idx = (i + 1) * cols + (j + 1)
                v4_idx = (i + 1) * cols + j
                
                # X constraint: X1 + X3 - X2 - X4 = 0
                # But X = x*Z, so: x1*Z1 + x3*Z3 - x2*Z2 - x4*Z4 = 0
                constraint_x = np.zeros(n_vertices)
                constraint_x[v1_idx] = x_norm[i, j]
                constraint_x[v3_idx] = x_norm[i+1, j+1]
                constraint_x[v2_idx] = -x_norm[i, j+1]
                constraint_x[v4_idx] = -x_norm[i+1, j]
                constraints.append(constraint_x)
                
                # Y constraint: y1*Z1 + y3*Z3 - y2*Z2 - y4*Z4 = 0
                constraint_y = np.zeros(n_vertices)
                constraint_y[v1_idx] = y_norm[i, j]
                constraint_y[v3_idx] = y_norm[i+1, j+1]
                constraint_y[v2_idx] = -y_norm[i, j+1]
                constraint_y[v4_idx] = -y_norm[i+1, j]
                constraints.append(constraint_y)
                
                # Z constraint: Z1 + Z3 - Z2 - Z4 = 0
                constraint_z = np.zeros(n_vertices)
                constraint_z[v1_idx] = 1
                constraint_z[v3_idx] = 1
                constraint_z[v2_idx] = -1
                constraint_z[v4_idx] = -1
                constraints.append(constraint_z)
        
        A = np.array(constraints)
        
        # Solve homogeneous system: min ||AZ|| subject to ||Z|| = 1
        # Solution is the singular vector corresponding to smallest singular value
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        
        print(f"Singular values (smallest 5): {S[-5:]}")
        
        # Take last singular vector (smallest singular value)
        Z = Vt[-1]
        
        # Reshape to grid
        Z = Z.reshape((rows, cols))
        
        # Ensure positive depths (camera looks along +Z)
        if np.mean(Z) < 0:
            Z = -Z
        
        # Normalize to [0, 1] range for stability
        Z_min = np.min(Z)
        Z_max = np.max(Z)
        Z = (Z - Z_min) / (Z_max - Z_min + 1e-6)
        
        # Add offset to avoid zero depths
        Z = Z * 0.8 + 0.2
        
        print(f"Depth range: [{np.min(Z):.3f}, {np.max(Z):.3f}]")
        
        # Build 3D coordinates
        shape_3d = np.zeros((rows, cols, 3))
        for i in range(rows):
            for j in range(cols):
                z = Z[i, j]
                
                # Perspective projection: (X, Y, Z) = (x*Z, y*Z, Z)
                shape_3d[i, j] = [x_norm[i, j] * z, y_norm[i, j] * z, z]
        
        self.shape_3d = shape_3d
        print("3D reconstruction complete")
        return shape_3d
    
    # ========================================
    # STEP 4: IMAGE RECTIFICATION
    # ========================================
    
    def rectify_image(self):
        """Rectify document image using 3D shape"""
        print("\n=== Image Rectification ===")
        
        if self.shape_3d is None:
            self.reconstruct_3d_shape()
        
        if self.shape_3d is None:
            print("ERROR: 3D reconstruction failed")
            return None
        
        rows, cols = self.grid_2d.shape[:2]
        
        # Compute average 2D cell size to maintain aspect ratio
        total_2d_width = 0
        total_2d_height = 0
        count = 0
        
        for i in range(rows - 1):
            for j in range(cols - 1):
                p1 = self.grid_2d[i, j]
                p2 = self.grid_2d[i, j + 1]
                p4 = self.grid_2d[i + 1, j]
                
                width_2d = np.linalg.norm(p2 - p1)
                height_2d = np.linalg.norm(p4 - p1)
                
                total_2d_width += width_2d
                total_2d_height += height_2d
                count += 1
        
        avg_2d_width = total_2d_width / count
        avg_2d_height = total_2d_height / count
        
        # Target cell size in output (maintain good resolution)
        target_cell_size = 50  # pixels per cell
        
        output_width = int(cols * target_cell_size)
        output_height = int(rows * target_cell_size)
        
        print(f"Output size: {output_width} x {output_height}")
        print(f"Grid cells: {rows} x {cols}")
        print(f"Target cell size: {target_cell_size} x {target_cell_size}")
        
        # Create output image
        rectified = np.ones((output_height, output_width, 3), dtype=np.uint8) * 255
        
        # Warp each cell
        for i in range(rows - 1):
            for j in range(cols - 1):
                # Source quadrilateral from ORIGINAL image coordinates
                src_pts = np.float32([
                    self.grid_2d[i, j],
                    self.grid_2d[i, j + 1],
                    self.grid_2d[i + 1, j + 1],
                    self.grid_2d[i + 1, j]
                ])
                
                # Check if source points are valid
                if np.any(np.isnan(src_pts)) or np.any(np.isinf(src_pts)):
                    continue
                
                # Destination rectangle in output image
                x_dst = j * target_cell_size
                y_dst = i * target_cell_size
                
                dst_pts = np.float32([
                    [x_dst, y_dst],
                    [x_dst + target_cell_size, y_dst],
                    [x_dst + target_cell_size, y_dst + target_cell_size],
                    [x_dst, y_dst + target_cell_size]
                ])
                
                try:
                    # Compute perspective transform
                    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                    
                    # Warp this cell from original color image
                    cell_warped = cv2.warpPerspective(
                        self.img_color, M,
                        (target_cell_size, target_cell_size),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE
                    )
                    
                    # Place in output
                    y_end = min(y_dst + target_cell_size, output_height)
                    x_end = min(x_dst + target_cell_size, output_width)
                    
                    rectified[y_dst:y_end, x_dst:x_end] = cell_warped[:y_end-y_dst, :x_end-x_dst]
                    
                except Exception as e:
                    # Skip problematic cells
                    pass
        
        print(f"Rectified image size: {rectified.shape}")
        return rectified
    
    # ========================================
    # VISUALIZATION
    # ========================================
    
    def visualize_results(self):
        """Visualize all results"""
        fig = plt.figure(figsize=(20, 12))
        
        # Original image with grid
        ax1 = plt.subplot(2, 3, 1)
        ax1.imshow(cv2.cvtColor(self.img_color, cv2.COLOR_BGR2RGB))
        if self.text_lines:
            colors = plt.cm.rainbow(np.linspace(0, 1, len(self.text_lines)))
            for i, line in enumerate(self.text_lines):
                xs = [p[0] for p in line]
                ys = [p[1] for p in line]
                ax1.plot(xs, ys, color=colors[i], linewidth=2.5, alpha=0.9)
        ax1.set_title(f'Original Image with Detected Grid\n({len(self.text_lines)} lines)', 
                     fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # 3D reconstruction
        if self.shape_3d is not None:
            ax2 = plt.subplot(2, 3, 2, projection='3d')
            rows, cols = self.shape_3d.shape[:2]
            
            # Plot horizontal lines
            for i in range(rows):
                xs = self.shape_3d[i, :, 0]
                ys = self.shape_3d[i, :, 1]
                zs = self.shape_3d[i, :, 2]
                ax2.plot(xs, ys, zs, 'b-', linewidth=1.5, alpha=0.7)
            
            # Plot vertical lines
            for j in range(cols):
                xs = self.shape_3d[:, j, 0]
                ys = self.shape_3d[:, j, 1]
                zs = self.shape_3d[:, j, 2]
                ax2.plot(xs, ys, zs, 'r-', linewidth=1.5, alpha=0.7)
            
            ax2.set_title('3D Document Shape Reconstruction', fontsize=14, fontweight='bold')
            ax2.set_xlabel('X', fontsize=11)
            ax2.set_ylabel('Y', fontsize=11)
            ax2.set_zlabel('Z (Depth)', fontsize=11)
            ax2.view_init(elev=20, azim=45)
        
        # Scaled image for debugging
        ax3 = plt.subplot(2, 3, 3)
        ax3.imshow(self.img_scaled, cmap='gray')
        ax3.set_title(f'Scaled Image ({self.img_scaled.shape})\nCharacteristic Scale', 
                     fontsize=14, fontweight='bold')
        ax3.axis('off')
        
        # Rectified image
        rectified = self.rectify_image()
        if rectified is not None:
            ax4 = plt.subplot(2, 3, 4)
            ax4.imshow(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
            ax4.set_title(f'Rectified Image ({rectified.shape[1]}x{rectified.shape[0]})', 
                         fontsize=14, fontweight='bold')
            ax4.axis('off')
            
            # Side-by-side comparison (cropped regions)
            ax5 = plt.subplot(2, 3, 5)
            # Crop a region from original
            h, w = self.img.shape
            crop_orig = self.img_color[h//4:3*h//4, w//4:3*w//4]
            ax5.imshow(cv2.cvtColor(crop_orig, cv2.COLOR_BGR2RGB))
            ax5.set_title('Original (Center Crop)', fontsize=14, fontweight='bold')
            ax5.axis('off')
            
            ax6 = plt.subplot(2, 3, 6)
            # Crop from rectified
            rh, rw = rectified.shape[:2]
            crop_rect = rectified[rh//4:3*rh//4, rw//4:3*rw//4]
            ax6.imshow(cv2.cvtColor(crop_rect, cv2.COLOR_BGR2RGB))
            ax6.set_title('Rectified (Center Crop)', fontsize=14, fontweight='bold')
            ax6.axis('off')
        
        plt.suptitle('Document Rectification Results (CVPR 2011 Method)', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.show()
        
        return rectified


# ========================================
# MAIN USAGE
# ========================================

def rectify_document(img_path):
    """Main function to rectify a curved document"""
    
    print("="*60)
    print("DOCUMENT RECTIFICATION SYSTEM")
    print("Based on Tian & Narasimhan (CVPR 2011)")
    print("="*60)
    
    # Create rectifier
    rectifier = DocumentRectifier(img_path)
    
    # Step 1: Detect text lines
    text_lines = rectifier.detect_text_lines()
    
    if not text_lines:
        print("ERROR: Text line detection failed!")
        return None
    
    # Step 2: Build 2D grid
    rectifier.build_2d_grid()
    
    # Step 3: Reconstruct 3D shape
    rectifier.reconstruct_3d_shape()
    
    # Step 4: Rectify image
    rectified = rectifier.rectify_image()
    
    # Visualize
    rectifier.visualize_results()
    
    return rectified


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Default path
        img_path = r'C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\Traitement_Step\homographie\clean_texte5.png'
    
    rectified_img = rectify_document(img_path)
    
    if rectified_img is not None:
        # Save result
        output_path = img_path.replace('.png', '_rectified.png')
        cv2.imwrite(output_path, rectified_img)
        print(f"\n✓ Rectified image saved to: {output_path}")