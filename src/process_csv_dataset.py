import os
import pandas as pd
import numpy as np

def process_csv_dataset(base_path, output_csv):
    """
    Processes the Toronto Rehab CSV dataset structure:
    base_path/SubjectID/ExerciseID/Joint_Positions.csv
    base_path/SubjectID/ExerciseID/Labels.csv
    """
    all_data = []
    
    # Mapping for Kinect 25 joints to our subset (12 key joints)
    # Indices in the 25-joint set:
    # 5: L_Shoulder, 6: L_Elbow, 7: L_Wrist
    # 12: R_Shoulder, 13: R_Elbow, 14: R_Wrist
    # 18: L_Hip, 19: L_Knee, 20: L_Ankle
    # 22: R_Hip, 23: R_Knee, 24: R_Ankle
    key_joint_indices = [5, 6, 7, 12, 13, 14, 18, 19, 20, 22, 23, 24]
    
    print(f"Scanning directory: {base_path}")
    
    for subject in os.listdir(base_path):
        subject_path = os.path.join(base_path, subject)
        if not os.path.isdir(subject_path):
            continue
            
        for exercise in os.listdir(subject_path):
            ex_path = os.path.join(subject_path, exercise)
            pos_file = os.path.join(ex_path, "Joint_Positions.csv")
            label_file = os.path.join(ex_path, "Labels.csv")
            
            if os.path.exists(pos_file) and os.path.exists(label_file):
                print(f"Processing {subject}/{exercise}...")
                
                # Read positions and labels
                try:
                    # Joint_Positions has 3 coords per line, 25 lines per frame
                    pos_df = pd.read_csv(pos_file, header=None)
                    labels = pd.read_csv(label_file, header=None)
                    
                    num_frames = len(labels)
                    
                    for i in range(num_frames):
                        frame_pos = pos_df.iloc[i*25 : (i+1)*25]
                        
                        # Extract only key joints
                        row = []
                        for idx in key_joint_indices:
                            # Get x, y, z for this joint
                            joint_coords = frame_pos.iloc[idx].values
                            row.extend(joint_coords)
                            row.append(1.0) # Dummy visibility since CSV doesn't have it
                        
                        # Label: 1 is usually Correct, others are Incorrect
                        label_val = labels.iloc[i].values[0]
                        label_str = "Correct" if label_val == 1 else "Incorrect"
                        
                        row.append(label_str)
                        all_data.append(row)
                        
                except Exception as e:
                    print(f"Error processing {pos_file}: {e}")

    if all_data:
        # Create columns: x0, y0, z0, v0, ... (for 12 joints)
        columns = []
        for i in range(len(key_joint_indices)):
            columns.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
        columns.append('label')
        
        df = pd.DataFrame(all_data, columns=columns)
        df.to_csv(output_csv, index=False)
        print(f"Successfully processed {len(df)} frames. Saved to {output_csv}")
    else:
        print("No data found.")

if __name__ == "__main__":
    dataset_base = r"C:\Users\ADMIN\Desktop\archive\data_new"
    output = "dataset/landmarks_data.csv"
    
    if not os.path.exists("dataset"):
        os.makedirs("dataset")
        
    process_csv_dataset(dataset_base, output)
