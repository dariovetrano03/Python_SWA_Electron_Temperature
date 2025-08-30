import os
import numpy as np
import cdflib
from scipy.interpolate import RegularGridInterpolator


# Costanti fisiche
e = 1.602176634e-19      # carica elementare [C]
m_e = 9.10938356e-31     # massa dell'elettrone [kg]
k_B = 1.380649e-23       # costante di Boltzmann [J/K]

def processing_file_EAS(file_path, energy_min = 10, energy_max = 68, ):
    cdf = cdflib.CDF(file_path)

    file_path_lower = file_path.lower()  # per essere case-insensitive
    if "eas1" in file_path_lower:
        i = '1'
    elif "eas2" in file_path_lower:
        i = '2'
    else:
        raise ValueError(f"Could not determine EAS instrument from file path: {file_path}")
        
    units = cdf.varattsget(f'SWA_EAS{i}_DATA')['UNITS']

    energy_table_eV = cdf.varget(f'SWA_EAS{i}_ENERGY')  
    if energy_table_eV.ndim == 2:
        energy_eV = energy_table_eV[0, :]
    elif energy_table_eV.ndim == 1:
        energy_eV = energy_table_eV
    else:
        raise ValueError(f"Unexpected shape for energy table: {energy_table_eV.shape}")

    energy_du = cdf.varget(f'SWA_EAS{i}_ENERGY_delta_upper')
    energy_dl = cdf.varget(f'SWA_EAS{i}_ENERGY_delta_lower')

    rot_EAS_to_RTN = cdf.varget(f'EAS{i}_TO_RTN')
  
    psd_data_km = cdf.varget(f'SWA_EAS{i}_DATA')  # [time, elev, energy, azim]

    # Conversione PSD: [s^3/km^6] → [s^3/m^6] 
    psd_data = psd_data_km / 1e18

    psd_data = np.transpose(psd_data, axes=(0, 2, 1, 3)) # ora [time, energy, elev, azim]

    epoch = cdf.varget('EPOCH')
 
    az = np.squeeze(cdf.varget('SWA_EAS_AZIMUTH'))          
    el = np.squeeze(cdf.varget('SWA_EAS_ELEVATION'))      
    az_du = np.squeeze(cdf.varget('SWA_EAS_AZIMUTH_delta_upper'))
    az_dl = np.squeeze(cdf.varget('SWA_EAS_AZIMUTH_delta_lower'))
    el_du = np.squeeze(cdf.varget('SWA_EAS_ELEVATION_delta_upper'))
    el_dl = np.squeeze(cdf.varget('SWA_EAS_ELEVATION_delta_lower'))


    energy_mask = (energy_eV > energy_min) & (energy_eV < energy_max)
    energy_eV = energy_eV[energy_mask]

    psd_data = psd_data[:, energy_mask, :, :]

    d_energy_eV = np.abs(energy_du[energy_mask] - energy_dl[energy_mask])

    Temp_file = np.zeros_like(epoch, dtype=float)

    psd_data_rot = np.zeros_like(psd_data, dtype = float)
    
    for t in range(len(epoch)):
        f_3d = psd_data[t, :, :, :]          # [el, en, az]
        matr_rot = rot_EAS_to_RTN[t, :, :]
        
        # Bin angolari
        d_az = (np.abs(np.diff(az)).tolist() + [np.abs(np.diff(az))[-1]]) if np.all(az_du == az_dl) else np.abs(az_du - az_dl)
        d_el = (np.abs(np.diff(el)).tolist() + [np.abs(np.diff(el))[-1]]) if np.all(el_du == el_dl) else np.abs(el_du - el_dl)

        az_rad = np.deg2rad(az)
        el_rad = np.deg2rad(el)
        d_az_rad = np.deg2rad(d_az)
        d_el_rad = np.deg2rad(d_el)

        theta_rad = np.pi/2 + el_rad
        phi_rad = az_rad

        energy_J = energy_eV * e
        d_energy_J = d_energy_eV * e
        velocity_ms = np.sqrt(2 * energy_J / m_e)
        dv = d_energy_J / (m_e * velocity_ms)

        # Elemento di volume in v-space: d^3v
        d3v = (velocity_ms**2)[:, None, None] * np.sin(theta_rad)[None, :, None] * dv[:, None, None] * d_el_rad[None, :, None] * d_az_rad[None, None, :]

        dn = f_3d * d3v
        n = np.sum(dn)

        # Proiezione delle velocità su x, y, z per calcolo V_plasma == V_p  
        v_x = velocity_ms[:, None, None] * np.sin(theta_rad)[None, :, None] * np.cos(phi_rad)[None, None, :]
        v_y = velocity_ms[:, None, None] * np.sin(theta_rad)[None, :, None] * np.sin(phi_rad)[None, None, :]
        v_z = velocity_ms[:, None, None] * np.cos(theta_rad)[None, :, None]

        v_z = np.repeat(v_z, repeats=32, axis=2)

        if n != 0:
            Vx = np.sum(v_x * dn) / n
            Vy = np.sum(v_y * dn) / n
            Vz = np.sum(v_z * dn) / n

            V_p = np.sqrt(Vx**2 + Vy**2 + Vz**2)

            # Sottraggo plasma bulk velocity per considerare solo velocità termica
            w_x = v_x - Vx
            w_y = v_y - Vy
            w_z = v_z - Vz

            Pxx = m_e * np.sum(w_x**2 * dn)
            Pyy = m_e * np.sum(w_y**2 * dn)
            Pzz = m_e * np.sum(w_z**2 * dn)

            P_diag = np.array([Pxx, Pyy, Pzz])

            Trace_P = Pxx + Pyy + Pzz
            T_K = Trace_P / (3 * n * k_B)
            T_eV = T_K * k_B / e

            Temp_file[t] = T_K
        else:
            Vx = np.nan
            Vy = np.nan
            Vz = np.nan
            V_p = np.nan
            
            Temp_file[t] = np.nan
            zero_counter += 1
        
        # Flatten (ravel) tutte e tre le componenti per avere vettori 1D coerenti
        v_x_flat = v_x.ravel()
        v_y_flat = v_y.ravel()
        v_z_flat = v_z.ravel()
        
        # Stack per ottenere matrice (3, N)
        v_cart = np.stack([v_x_flat, v_y_flat, v_z_flat], axis=0)  # shape (3, N)
       
        # Applica rotazione
        v_rot = matr_rot @ v_cart  # shape (3, N)

        # Estrai componenti ruotate
        x_rot, y_rot, z_rot = v_rot
   
        # Calcola le coordinate sferiche ruotate
        V_new = np.linalg.norm(v_rot, axis=0)           # modulo velocità
        Theta_new = np.arccos(z_rot / V_new)            # colatitudine [0, pi]
        Phi_new = np.arctan2(y_rot, x_rot)              # azimuth [-pi, pi]

        el_rot = np.pi/2 - Theta_new 
        az_rot = Phi_new

        el_rot = np.reshape(el_rot, v_x.shape)
        az_rot = np.reshape(az_rot, v_x.shape)


        # Ricostruisci el_rot_3d e az_rot_3d
        el_rot_3d = el_rot.reshape(14, 16, 32)
        az_rot_3d = az_rot.reshape(14, 16, 32)
        
        # Scegli un energy bin, ad esempio 0
        el_rot_single = el_rot_3d[0]
        
        # Definisci la griglia originale per interpolazione
        v_grid = velocity_ms                            # vettore velocità
        theta_grid = theta_rad                          # vettore theta (colatitudine)
        phi_grid = phi_rad                              # vettore phi (azimuth)
        
        # Crea interpolatore sulla griglia originale (PSD)
        interpolator = RegularGridInterpolator(
            (v_grid, theta_grid, phi_grid),
            f_3d,
            bounds_error=False,
            fill_value=0.0
        )
        
        # Prepara i punti per l'interpolazione: shape (N, 3)
        points = np.stack([V_new, Theta_new, Phi_new], axis=-1)
        
        # Interpola per ottenere PSD ruotata nei punti corrispondenti
        f_rotated_flat = interpolator(points)
        
        # Rimodella la PSD ruotata alla shape originale (en, el, az)
        f_rotated = f_rotated_flat.reshape(f_3d.shape)
        
        # Salva nel tensore completo per tutti i timestamp
        psd_data_rot[t, :, :, :] = f_rotated 

    return epoch, Temp_file, P_diag, psd_data_rot, el_rot, az_rot, rot_EAS_to_RTN



