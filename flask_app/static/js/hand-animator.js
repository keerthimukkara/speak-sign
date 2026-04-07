/**
 * High-Quality ISL Hand Animation System
 * Uses smooth interpolation and realistic hand rendering
 * Enhanced for clear finger visibility and fluid animations
 */

class ISLHandAnimator {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.width = canvas.width;
        this.height = canvas.height;
        
        // Animation state
        this.currentFrame = 0;
        this.frames = [];
        this.isPlaying = false;
        this.animationId = null;
        this.fps = 24;  // Smooth 24fps
        
        // Sub-frame interpolation for extra smoothness
        this.subFrames = 2;  // 2 interpolated frames between each keyframe
        this.currentSubFrame = 0;
        
        // Previous frame for interpolation
        this.prevFrameData = null;
        
        // Hand configuration - enhanced colors
        this.handConfig = {
            skinColor: '#FFDAB9',      // Peach skin
            skinColorDark: '#DEB887',  // Darker outline
            outlineColor: '#A0522D',   // Strong outline
            nailColor: '#FFE4E1',
            jointColor: '#FFD39B',     // Visible joints
            shadowColor: 'rgba(0, 0, 0, 0.15)',
            fingerHighlight: '#FFF5EE' // Highlight on fingers
        };
        
        // Avatar body position
        this.body = {
            centerX: 250,
            centerY: 200,
            shoulderRightX: 310,
            shoulderLeftX: 190,
            shoulderY: 290
        };
        
        // Hand rendering scale - LARGER for better visibility
        this.handScale = 180;  // Increased from 120
        this.handBaseScale = 2.5;  // Increased from 2.0
        
        // Pose connections for drawing stick figure
        this.pose_connections = [
            [0,1], [1,2], [2,3], [3,7], // face
            [0,4], [4,5], [5,6], [6,8],
            [9,10], // mouth
            [11,12], [11,13], [13,15], [15,17], [15,19], [15,21], [17,19], // left arm
            [12,14], [14,16], [16,18], [16,20], [16,22], [18,20], // right arm
            [11,23], [12,24], [23,24], // shoulders to hips
            [23,25], [25,27], [27,29], [29,31], // left leg
            [24,26], [26,28], [28,30], [30,32] // right leg
        ];
    }
    
    // Smooth easing functions
    easeInOutCubic(t) {
        return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    }
    
    easeOutBack(t) {
        const c1 = 1.70158;
        const c3 = c1 + 1;
        return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
    }
    
    // Interpolate between two hand poses
    interpolateHands(hand1, hand2, t) {
        if (!hand1 || !hand2) return hand1 || hand2;
        
        const eased = this.easeInOutCubic(t);
        const result = [];
        
        for (let i = 0; i < 21; i++) {
            result.push({
                x: hand1[i].x + (hand2[i].x - hand1[i].x) * eased,
                y: hand1[i].y + (hand2[i].y - hand1[i].y) * eased,
                z: (hand1[i].z || 0) + ((hand2[i].z || 0) - (hand1[i].z || 0)) * eased
            });
        }
        
        return result;
    }
    
    interpolatePose(pose1, pose2, t) {
        if (!pose1 || !pose2) return pose1 || pose2;
        
        const eased = this.easeInOutCubic(t);
        const result = [];
        
        for (let i = 0; i < 33; i++) {
            result.push({
                x: pose1[i].x + (pose2[i].x - pose1[i].x) * eased,
                y: pose1[i].y + (pose2[i].y - pose1[i].y) * eased,
                z: (pose1[i].z || 0) + ((pose2[i].z || 0) - (pose1[i].z || 0)) * eased
            });
        }
        
        return result;
    }
    
    // Draw the complete avatar with animated hands
    drawFrame(frame) {
        const ctx = this.ctx;
        ctx.clearRect(0, 0, this.width, this.height);
        
        // Background gradient
        const bgGrad = ctx.createLinearGradient(0, 0, 0, this.height);
        bgGrad.addColorStop(0, '#E8F4FC');
        bgGrad.addColorStop(1, '#D4E9F7');
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, this.width, this.height);
        
        // Draw body
        this.drawBody(ctx);
        
        // Draw pose first (stick figure for body positioning)
        if (frame.pose) {
            this.drawPose(ctx, frame.pose);
        }
        
        // Draw facial expression
        if (frame.facial_expression) {
            this.drawFace(ctx, frame.facial_expression);
        }
        
        // Draw hands with enhanced quality (on top of body)
        if (frame.right_hand && frame.right_hand.keypoints) {
            this.drawHand(ctx, frame.right_hand.keypoints, 'right');
        }
        
        if (frame.left_hand && frame.left_hand.keypoints) {
            this.drawHand(ctx, frame.left_hand.keypoints, 'left');
        }
        
        // Draw sign label
        this.drawSignLabel(ctx, frame.sign);
    }
    
    drawBody(ctx) {
        const cx = this.body.centerX;
        
        // Torso
        ctx.fillStyle = '#3498db';
        ctx.beginPath();
        ctx.moveTo(cx - 60, 280);
        ctx.lineTo(cx + 60, 280);
        ctx.lineTo(cx + 70, 450);
        ctx.lineTo(cx - 70, 450);
        ctx.closePath();
        ctx.fill();
        
        // Neck
        ctx.fillStyle = this.handConfig.skinColor;
        ctx.fillRect(cx - 15, 220, 30, 65);
        
        // Head
        ctx.beginPath();
        ctx.ellipse(cx, 160, 55, 70, 0, 0, 2 * Math.PI);
        ctx.fill();
        
        // Hair
        ctx.fillStyle = '#2c3e50';
        ctx.beginPath();
        ctx.ellipse(cx, 130, 58, 50, 0, Math.PI, 2 * Math.PI);
        ctx.fill();
        
        // Ears
        ctx.fillStyle = this.handConfig.skinColor;
        ctx.beginPath();
        ctx.ellipse(cx - 55, 160, 10, 15, 0, 0, 2 * Math.PI);
        ctx.fill();
        ctx.beginPath();
        ctx.ellipse(cx + 55, 160, 10, 15, 0, 0, 2 * Math.PI);
        ctx.fill();
        
        // Shoulders
        ctx.fillStyle = '#3498db';
        ctx.beginPath();
        ctx.ellipse(cx - 70, 290, 25, 15, 0, 0, 2 * Math.PI);
        ctx.fill();
        ctx.beginPath();
        ctx.ellipse(cx + 70, 290, 25, 15, 0, 0, 2 * Math.PI);
        ctx.fill();
    }
    
    drawFace(ctx, expr) {
        const cx = this.body.centerX;
        const eyeY = 155;
        
        // Eyes
        ctx.fillStyle = 'white';
        ctx.beginPath();
        ctx.ellipse(cx - 20, eyeY, 8, 10, 0, 0, 2 * Math.PI);
        ctx.fill();
        ctx.beginPath();
        ctx.ellipse(cx + 20, eyeY, 8, 10, 0, 0, 2 * Math.PI);
        ctx.fill();
        
        // Pupils
        ctx.fillStyle = '#2c3e50';
        ctx.beginPath();
        ctx.arc(cx - 20, eyeY, 4, 0, 2 * Math.PI);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(cx + 20, eyeY, 4, 0, 2 * Math.PI);
        ctx.fill();
        
        // Eyebrows
        const browOffset = (expr.eyebrows || 0) * 5;
        ctx.strokeStyle = '#2c3e50';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(cx - 28, 140 - browOffset);
        ctx.lineTo(cx - 12, 138 - browOffset);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx + 12, 138 - browOffset);
        ctx.lineTo(cx + 28, 140 - browOffset);
        ctx.stroke();
        
        // Nose
        ctx.strokeStyle = this.handConfig.skinColorDark;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx, 155);
        ctx.lineTo(cx - 5, 175);
        ctx.lineTo(cx + 5, 175);
        ctx.stroke();
        
        // Mouth
        const mouthCurve = expr.mouth_curve || 0;
        ctx.strokeStyle = '#C0392B';
        ctx.lineWidth = 3;
        ctx.beginPath();
        if (mouthCurve > 0.1) {
            ctx.arc(cx, 190, 15, 0.1 * Math.PI, 0.9 * Math.PI);
        } else if (mouthCurve < -0.1) {
            ctx.arc(cx, 200, 12, 1.1 * Math.PI, 1.9 * Math.PI);
        } else {
            ctx.moveTo(cx - 15, 195);
            ctx.lineTo(cx + 15, 195);
        }
        ctx.stroke();
    }
    
    drawHand(ctx, keypoints, side) {
        if (!keypoints || keypoints.length < 21) return;
        
        // Normalize hand position to screen coordinates
        const pts = keypoints.map(kp => {
            let x = kp.x * this.width;
            let y = kp.y * this.height;
            // Mirror left hand for correct orientation
            if (side === 'left') x = this.width - x;
            return { x, y, z: kp.z || 0 };
        });
        
        // Draw shadow first (depth effect)
        this.drawHandShadow(ctx, pts);
        
        // Draw palm with gradient
        this.drawPalmEnhanced(ctx, pts);
        
        // Draw all 5 fingers with high quality
        this.drawFingerEnhanced(ctx, pts, [1, 2, 3, 4], 14);      // Thumb (thicker)
        this.drawFingerEnhanced(ctx, pts, [5, 6, 7, 8], 13);      // Index
        this.drawFingerEnhanced(ctx, pts, [9, 10, 11, 12], 13);   // Middle
        this.drawFingerEnhanced(ctx, pts, [13, 14, 15, 16], 12);  // Ring
        this.drawFingerEnhanced(ctx, pts, [17, 18, 19, 20], 11);  // Pinky
        
        // Draw knuckle connections
        this.drawKnuckleConnections(ctx, pts);
        
        // Draw joints (larger, more visible)
        this.drawJointsEnhanced(ctx, pts);
        
        // Draw fingernails
        this.drawNails(ctx, pts);
    }
    
    drawHandShadow(ctx, pts) {
        ctx.save();
        ctx.fillStyle = this.handConfig.shadowColor;
        
        // Palm shadow
        ctx.beginPath();
        ctx.moveTo(pts[0].x + 3, pts[0].y + 5);
        ctx.lineTo(pts[5].x + 3, pts[5].y + 5);
        ctx.lineTo(pts[9].x + 3, pts[9].y + 5);
        ctx.lineTo(pts[13].x + 3, pts[13].y + 5);
        ctx.lineTo(pts[17].x + 3, pts[17].y + 5);
        ctx.closePath();
        ctx.fill();
        
        ctx.restore();
    }
    
    drawPose(ctx, pose) {
        if (!pose || pose.length < 33) return;
        
        ctx.save();
        ctx.strokeStyle = '#000000';
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        
        // Transform points to canvas
        const pts = pose.map(kp => ({
            x: kp.x * this.width,
            y: kp.y * this.height
        }));
        
        // Draw connections
        this.pose_connections.forEach(([i, j]) => {
            if (pts[i] && pts[j]) {
                ctx.beginPath();
                ctx.moveTo(pts[i].x, pts[i].y);
                ctx.lineTo(pts[j].x, pts[j].y);
                ctx.stroke();
            }
        });
        
        // Draw joints
        ctx.fillStyle = '#FF0000';
        pts.forEach(pt => {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 4, 0, 2 * Math.PI);
            ctx.fill();
        });
        
        ctx.restore();
    }
    
    drawPalmEnhanced(ctx, pts) {
        // Draw palm with gradient fill for quality
        ctx.save();
        
        // Palm shape - wrist to base of fingers
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        ctx.lineTo(pts[5].x, pts[5].y);
        ctx.lineTo(pts[9].x, pts[9].y);
        ctx.lineTo(pts[13].x, pts[13].y);
        ctx.lineTo(pts[17].x, pts[17].y);
        ctx.bezierCurveTo(
            pts[17].x + (pts[0].x - pts[17].x) * 0.3, pts[17].y,
            pts[0].x, pts[0].y + 20,
            pts[0].x, pts[0].y
        );
        ctx.closePath();
        
        // Gradient fill
        const grad = ctx.createLinearGradient(pts[0].x, pts[0].y, (pts[5].x + pts[17].x) / 2, (pts[5].y + pts[17].y) / 2);
        grad.addColorStop(0, '#FFD4B8');
        grad.addColorStop(1, '#F5C399');
        ctx.fillStyle = grad;
        ctx.fill();
        
        // Outline
        ctx.strokeStyle = '#CD8860';
        ctx.lineWidth = 2.5;
        ctx.stroke();
        
        ctx.restore();
    }
    
    drawFingerEnhanced(ctx, pts, indices, lineWidth) {
        if (indices.length < 2) return;
        
        ctx.save();
        ctx.lineWidth = lineWidth;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#F5C399';
        
        // Draw segments with shadows
        for (let i = 0; i < indices.length - 1; i++) {
            const p1 = pts[indices[i]];
            const p2 = pts[indices[i + 1]];
            
            // Shadow
            ctx.strokeStyle = 'rgba(139, 69, 19, 0.2)';
            ctx.lineWidth = lineWidth + 2;
            ctx.beginPath();
            ctx.moveTo(p1.x + 1.5, p1.y + 1.5);
            ctx.lineTo(p2.x + 1.5, p2.y + 1.5);
            ctx.stroke();
            
            // Main line
            ctx.strokeStyle = '#F5C399';
            ctx.lineWidth = lineWidth;
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
            
            // Highlight
            ctx.strokeStyle = '#FFE5CC';
            ctx.lineWidth = lineWidth * 0.4;
            ctx.beginPath();
            ctx.moveTo(p1.x - 1, p1.y - 1);
            ctx.lineTo(p2.x - 1, p2.y - 1);
            ctx.stroke();
        }
        
        ctx.restore();
    }
    
    drawJointsEnhanced(ctx, pts) {
        ctx.save();
        
        // Draw joints as circles with shading
        const jointIndices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        
        jointIndices.forEach((idx, i) => {
            const pt = pts[idx];
            const radius = idx === 0 ? 5 : 3; // Wrist is larger
            
            // Shadow
            ctx.fillStyle = 'rgba(0, 0, 0, 0.2)';
            ctx.beginPath();
            ctx.arc(pt.x + 1, pt.y + 1, radius, 0, Math.PI * 2);
            ctx.fill();
            
            // Main joint
            const grad = ctx.createRadialGradient(pt.x - 1, pt.y - 1, 0, pt.x, pt.y, radius);
            grad.addColorStop(0, '#FFE5CC');
            grad.addColorStop(1, '#F5A852');
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
            ctx.fill();
            
            // Border
            ctx.strokeStyle = '#CD8860';
            ctx.lineWidth = 1;
            ctx.stroke();
        });
        
        ctx.restore();
    }
    
    drawKnuckleConnections(ctx, pts) {
        // Draw connections between finger bases for palm structure
        ctx.save();
        ctx.strokeStyle = this.handConfig.skinColorDark;
        ctx.lineWidth = 2;
        ctx.lineCap = 'round';
        
        // Connect MCP joints
        ctx.beginPath();
        ctx.moveTo(pts[5].x, pts[5].y);
        ctx.lineTo(pts[9].x, pts[9].y);
        ctx.lineTo(pts[13].x, pts[13].y);
        ctx.lineTo(pts[17].x, pts[17].y);
        ctx.stroke();
        
        ctx.restore();
    }
    
    drawArm(ctx, wrist, side) {
        const shoulderX = side === 'right' ? this.body.shoulderRightX : this.body.shoulderLeftX;
        const shoulderY = this.body.shoulderY;
        
        // Calculate elbow
        const dx = wrist.x - shoulderX;
        const dy = wrist.y - shoulderY;
        const angle = Math.atan2(dy, dx);
        const elbowX = shoulderX + Math.cos(angle) * 50;
        const elbowY = shoulderY + Math.sin(angle) * 50 + 15;
        
        ctx.save();
        ctx.lineCap = 'round';
        
        // Upper arm (sleeve)
        ctx.strokeStyle = '#2980B9';
        ctx.lineWidth = 24;
        ctx.beginPath();
        ctx.moveTo(shoulderX, shoulderY);
        ctx.lineTo(elbowX, elbowY);
        ctx.stroke();
        
        // Forearm (skin)
        ctx.strokeStyle = this.handConfig.skinColor;
        ctx.lineWidth = 20;
        ctx.beginPath();
        ctx.moveTo(elbowX, elbowY);
        ctx.lineTo(wrist.x, wrist.y);
        ctx.stroke();
        
        // Outline
        ctx.strokeStyle = this.handConfig.skinColorDark;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(elbowX, elbowY);
        ctx.lineTo(wrist.x, wrist.y);
        ctx.stroke();
        
        ctx.restore();
    }
    
    drawPalm(ctx, pts) {
        ctx.save();
        
        // Palm gradient for 3D effect
        const grad = ctx.createRadialGradient(
            pts[9].x, pts[9].y, 5,
            pts[9].x, pts[9].y, 60
        );
        grad.addColorStop(0, this.handConfig.fingerHighlight);
        grad.addColorStop(0.5, this.handConfig.skinColor);
        grad.addColorStop(1, this.handConfig.skinColorDark);
        
        ctx.fillStyle = grad;
        ctx.strokeStyle = this.handConfig.outlineColor;
        ctx.lineWidth = 2;
        
        // Enhanced palm shape including thumb base
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);  // Wrist
        ctx.lineTo(pts[1].x, pts[1].y);  // Thumb CMC
        ctx.lineTo(pts[5].x, pts[5].y);  // Index MCP
        ctx.lineTo(pts[9].x, pts[9].y);  // Middle MCP
        ctx.lineTo(pts[13].x, pts[13].y); // Ring MCP
        ctx.lineTo(pts[17].x, pts[17].y); // Pinky MCP
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        
        // Palm line details
        ctx.strokeStyle = this.handConfig.skinColorDark;
        ctx.lineWidth = 1;
        ctx.globalAlpha = 0.3;
        
        // Life line
        ctx.beginPath();
        ctx.moveTo(pts[1].x, pts[1].y);
        ctx.quadraticCurveTo(
            (pts[0].x + pts[9].x) / 2,
            (pts[0].y + pts[9].y) / 2,
            pts[17].x,
            pts[17].y
        );
        ctx.stroke();
        
        ctx.globalAlpha = 1;
        ctx.restore();
    }
    
    drawFinger(ctx, pts, indices, baseWidth) {
        ctx.save();
        
        // Draw each segment of the finger
        for (let i = 0; i < indices.length - 1; i++) {
            const p1 = pts[indices[i]];
            const p2 = pts[indices[i + 1]];
            const width = baseWidth * (1 - i * 0.15);  // Less taper for visibility
            
            // Calculate perpendicular for segment width
            const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);
            const perpX = Math.cos(angle + Math.PI/2);
            const perpY = Math.sin(angle + Math.PI/2);
            
            const w1 = width / 2;
            const w2 = width * 0.45;  // Slightly thicker at end
            
            // Draw finger segment with gradient
            const grad = ctx.createLinearGradient(
                p1.x - perpX * w1, p1.y - perpY * w1,
                p1.x + perpX * w1, p1.y + perpY * w1
            );
            grad.addColorStop(0, this.handConfig.skinColorDark);
            grad.addColorStop(0.3, this.handConfig.skinColor);
            grad.addColorStop(0.7, this.handConfig.fingerHighlight);
            grad.addColorStop(1, this.handConfig.skinColorDark);
            
            ctx.fillStyle = grad;
            ctx.strokeStyle = this.handConfig.outlineColor;
            ctx.lineWidth = 1.5;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            
            // Draw tapered finger segment
            ctx.beginPath();
            ctx.moveTo(p1.x - perpX * w1, p1.y - perpY * w1);
            ctx.lineTo(p2.x - perpX * w2, p2.y - perpY * w2);
            ctx.lineTo(p2.x + perpX * w2, p2.y + perpY * w2);
            ctx.lineTo(p1.x + perpX * w1, p1.y + perpY * w1);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
        }
        
        // Draw rounded fingertip
        const tipIdx = indices[indices.length - 1];
        const prevIdx = indices[indices.length - 2];
        const tip = pts[tipIdx];
        const prev = pts[prevIdx];
        const tipWidth = baseWidth * 0.35;
        
        const tipAngle = Math.atan2(tip.y - prev.y, tip.x - prev.x);
        
        ctx.fillStyle = this.handConfig.skinColor;
        ctx.strokeStyle = this.handConfig.outlineColor;
        ctx.lineWidth = 1.5;
        
        ctx.beginPath();
        ctx.ellipse(
            tip.x + Math.cos(tipAngle) * 2,
            tip.y + Math.sin(tipAngle) * 2,
            tipWidth, tipWidth * 0.8,
            tipAngle, 0, 2 * Math.PI
        );
        ctx.fill();
        ctx.stroke();
        
        ctx.restore();
    }
    
    drawJoints(ctx, pts) {
        ctx.save();
        
        // Joint categories with different sizes
        const tipJoints = [4, 8, 12, 16, 20];
        const midJoints = [3, 7, 11, 15, 19];  // DIP joints
        const pipJoints = [2, 6, 10, 14, 18];  // PIP joints
        const mcpJoints = [1, 5, 9, 13, 17];   // MCP joints
        
        // Draw MCP joints (knuckles) - largest
        mcpJoints.forEach(i => {
            const pt = pts[i];
            ctx.fillStyle = this.handConfig.jointColor;
            ctx.strokeStyle = this.handConfig.outlineColor;
            ctx.lineWidth = 1.5;
            
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 6, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        });
        
        // Draw PIP and mid joints
        [...pipJoints, ...midJoints].forEach(i => {
            const pt = pts[i];
            ctx.fillStyle = this.handConfig.jointColor;
            ctx.strokeStyle = this.handConfig.skinColorDark;
            ctx.lineWidth = 1;
            
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 4, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        });
        
        // Draw tip joints with highlight
        tipJoints.forEach(i => {
            const pt = pts[i];
            ctx.fillStyle = this.handConfig.fingerHighlight;
            ctx.strokeStyle = this.handConfig.skinColorDark;
            ctx.lineWidth = 1;
            
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 5, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        });
        
        // Draw wrist joint
        ctx.fillStyle = this.handConfig.jointColor;
        ctx.strokeStyle = this.handConfig.outlineColor;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pts[0].x, pts[0].y, 8, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
        
        ctx.restore();
    }
    
    drawNails(ctx, pts) {
        const tips = [4, 8, 12, 16, 20];
        
        ctx.save();
        ctx.fillStyle = this.handConfig.nailColor;
        ctx.strokeStyle = this.handConfig.skinColorDark;
        ctx.lineWidth = 1;
        
        tips.forEach(i => {
            const tip = pts[i];
            const prev = pts[i - 1];
            const angle = Math.atan2(tip.y - prev.y, tip.x - prev.x);
            
            ctx.save();
            ctx.translate(tip.x, tip.y);
            ctx.rotate(angle);
            
            ctx.beginPath();
            ctx.ellipse(4, 0, 5, 3.5, 0, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
            
            ctx.restore();
        });
        
        ctx.restore();
    }
    
    drawSignLabel(ctx, sign) {
        if (!sign) return;
        
        ctx.save();
        
        // Label background
        ctx.fillStyle = 'rgba(44, 62, 80, 0.9)';
        ctx.beginPath();
        ctx.roundRect(175, 460, 150, 30, 8);
        ctx.fill();
        
        // Label text
        ctx.fillStyle = '#FFFFFF';
        ctx.font = 'bold 16px Poppins, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(sign, 250, 475);
        
        ctx.restore();
    }
    
    // Play animation with smooth interpolation
    play(frames) {
        this.frames = frames;
        this.currentFrame = 0;
        this.currentSubFrame = 0;
        this.prevFrameData = null;
        this.isPlaying = true;
        this.animateSmooth();
    }
    
    animateSmooth() {
        if (!this.isPlaying || this.currentFrame >= this.frames.length) {
            this.isPlaying = false;
            return;
        }
        
        const currentFrameData = this.frames[this.currentFrame];
        const nextFrame = this.frames[this.currentFrame + 1];
        
        // If we have a next frame, interpolate between current and next
        if (nextFrame && this.currentSubFrame < this.subFrames) {
            const t = (this.currentSubFrame + 1) / (this.subFrames + 1);
            const interpolatedFrame = this.interpolateFrames(currentFrameData, nextFrame, t);
            this.drawFrame(interpolatedFrame);
            this.currentSubFrame++;
        } else {
            // Draw the actual keyframe
            this.drawFrame(currentFrameData);
            this.currentFrame++;
            this.currentSubFrame = 0;
        }
        
        // Timing for smooth animation
        const frameDelay = 1000 / (this.fps * (this.subFrames + 1));
        this.animationId = setTimeout(() => this.animateSmooth(), frameDelay);
    }
    
    interpolateFrames(frame1, frame2, t) {
        const eased = this.easeInOutCubic(t);
        
        const result = {
            sign: frame1.sign,
            facial_expression: frame1.facial_expression
        };
        
        // Interpolate right hand
        if (frame1.right_hand && frame2.right_hand) {
            result.right_hand = {
                keypoints: this.interpolateHands(
                    frame1.right_hand.keypoints,
                    frame2.right_hand.keypoints,
                    eased
                ),
                connections: frame1.right_hand.connections
            };
        } else {
            result.right_hand = frame1.right_hand;
        }
        
        // Interpolate left hand
        if (frame1.left_hand && frame2.left_hand) {
            result.left_hand = {
                keypoints: this.interpolateHands(
                    frame1.left_hand.keypoints,
                    frame2.left_hand.keypoints,
                    eased
                ),
                connections: frame1.left_hand.connections
            };
        } else {
            result.left_hand = frame1.left_hand;
        }
        
        // Interpolate pose
        if (frame1.pose && frame2.pose) {
            result.pose = this.interpolatePose(frame1.pose, frame2.pose, eased);
        } else {
            result.pose = frame1.pose;
        }
        
        return result;
    }
    
    animate() {
        // Fallback simple animation
        if (!this.isPlaying || this.currentFrame >= this.frames.length) {
            this.isPlaying = false;
            return;
        }
        
        this.drawFrame(this.frames[this.currentFrame]);
        this.currentFrame++;
        
        this.animationId = setTimeout(() => this.animate(), 1000 / this.fps);
    }
    
    stop() {
        this.isPlaying = false;
        if (this.animationId) {
            clearTimeout(this.animationId);
        }
    }
}

// Export for use
window.ISLHandAnimator = ISLHandAnimator;
