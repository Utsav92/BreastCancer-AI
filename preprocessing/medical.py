from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import zoom

def normalize(array):
    x = np.asarray(array, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite image pixels")
    lo,hi = np.percentile(x,[.5,99.5])
    return np.clip((x-lo)/max(float(hi-lo),1e-6),0,1)

def read_dicom(path):
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut, apply_presentation_lut
    ds = pydicom.dcmread(path)
    if int(getattr(ds,"NumberOfFrames",1)) != 1 or int(getattr(ds,"SamplesPerPixel",1)) != 1:
        raise ValueError("Use an explicit multiframe/RGB adapter for this DICOM")
    x = apply_modality_lut(ds.pixel_array,ds)
    x = apply_voi_lut(x,ds)
    has_presentation = hasattr(ds,"PresentationLUTSequence") or hasattr(ds,"PresentationLUTShape")
    x = apply_presentation_lut(x,ds) if has_presentation else x
    if ds.PhotometricInterpretation == "MONOCHROME1" and not has_presentation:
        x = x.max() + x.min() - x
    return normalize(x), {"spacing":list(map(float,ds.PixelSpacing)) if hasattr(ds,"PixelSpacing") else None,"modality":str(getattr(ds,"Modality","unknown"))}

def read_image(path, channels=1):
    if Path(path).suffix.lower() in {".dcm",".dicom"}:
        x,_ = read_dicom(path)
        im = Image.fromarray((x*255).astype("uint8"))
    else:
        with Image.open(path) as src:
            im = ImageOps.exif_transpose(src).copy()
        # Preserve contrast in 16-bit TIFF/PNG and floating-point source rasters.
        # PIL's direct L conversion would clip most values above 255.
        if im.mode in {"I","I;16","I;16B","I;16L","F"}:
            im=Image.fromarray((normalize(np.asarray(im))*255).astype("uint8"))
    return im.convert("RGB" if channels == 3 else "L")

def letterbox(im, size=224, mask=False):
    """Same geometric transform for image and mask; nearest-neighbor preserves labels."""
    w,h = im.size
    scale = min(size/w,size/h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    resized = im.resize((nw,nh), Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
    result = Image.new(im.mode,(size,size),0)
    result.paste(resized,((size-nw)//2,(size-nh)//2))
    return result

def transform_boxes(boxes, original_size, size):
    w,h = original_size
    scale = min(size/w,size/h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    out = np.array(boxes,dtype=np.float32).reshape(-1,4)
    out[:,[0,2]] = out[:,[0,2]]*(nw/w)+(size-nw)//2
    out[:,[1,3]] = out[:,[1,3]]*(nh/h)+(size-nh)//2
    return out

def clahe(im):
    import cv2
    return Image.fromarray(cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(np.array(im.convert("L"))))

def stain_normalize(im, reference_mean, reference_std):
    """Reinhard LAB normalization. Reference statistics must come from training only."""
    import cv2
    lab = cv2.cvtColor(np.array(im.convert("RGB")),cv2.COLOR_RGB2LAB).astype(np.float32)
    result = (lab-lab.mean((0,1)))/np.maximum(lab.std((0,1)),1e-6)*np.asarray(reference_std)+np.asarray(reference_mean)
    return Image.fromarray(cv2.cvtColor(np.clip(result,0,255).astype("uint8"),cv2.COLOR_LAB2RGB))

def extract_patches(im, size=512, stride=384):
    for y in range(0,im.height,stride):
        for x in range(0,im.width,stride):
            yield im.crop((x,y,x+size,y+size)), (x,y)

def extract_roi(im,box,mask=None,margin=0):
    x1,y1,x2,y2=map(int,box)
    if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):raise ValueError("Invalid source ROI")
    crop=(max(0,x1-margin),max(0,y1-margin),min(im.width,x2+margin),min(im.height,y2+margin))
    if mask is not None and mask.size!=im.size:raise ValueError("ROI mask geometry must match source image")
    return im.crop(crop),mask.crop(crop) if mask is not None else None,crop

def load_dicom_series(paths):
    """Spatially sort one conventional series. Reject mixed series and irregular geometry."""
    import pydicom
    from pydicom.pixels import apply_modality_lut
    series = [pydicom.dcmread(p) for p in paths]
    if len(series)<2 or len({str(s.SeriesInstanceUID) for s in series})!=1:
        raise ValueError("Supply at least two slices from exactly one DICOM series")
    first = series[0]
    orientation = np.asarray(first.ImageOrientationPatient,dtype=float)
    normal = np.cross(orientation[:3],orientation[3:])
    if any(not np.allclose(s.ImageOrientationPatient,orientation,atol=1e-4) or not np.allclose(s.PixelSpacing,first.PixelSpacing) for s in series):
        raise ValueError("Inconsistent series orientation/spacing")
    series.sort(key=lambda s:float(np.dot(s.ImagePositionPatient,normal)))
    positions = np.array([s.ImagePositionPatient for s in series],float)
    deltas = np.diff(positions,axis=0)
    distances = deltas @ normal
    if np.any(distances<=0) or not np.allclose(distances,distances[0],rtol=.05) or not np.allclose(deltas,distances[:,None]*normal,atol=.1):
        raise ValueError("Nonuniform, duplicate, or tilted slices require geometry-aware resampling")
    volume = normalize(np.stack([apply_modality_lut(s.pixel_array,s) for s in series]))
    # Array axes: slice, row, column; affine maps to patient LPS coordinates.
    spacing = np.array([distances[0],*map(float,first.PixelSpacing)])
    affine = np.eye(4)
    affine[:3,0]=normal*spacing[0]
    affine[:3,1]=orientation[3:]*spacing[1]
    affine[:3,2]=orientation[:3]*spacing[2]
    affine[:3,3]=positions[0]
    return volume, {"spacing":spacing.tolist(),"affine_lps":affine.tolist(),"series_description":str(getattr(first,"SeriesDescription","unknown"))}

def load_nifti(path):
    import nibabel as nib
    volume = nib.as_closest_canonical(nib.load(path))
    if len(volume.shape)!=3:
        raise ValueError("Choose one sequence/timepoint before loading a 4D MRI")
    return normalize(volume.get_fdata(dtype=np.float32)), {"spacing":list(map(float,volume.header.get_zooms()[:3])),"affine_ras":volume.affine.tolist()}

def resample_volume(volume, spacing, target=(2.,2.,2.), mask=False, max_voxels=16_000_000):
    factors = np.asarray(spacing)/np.asarray(target)
    if np.prod(np.asarray(volume.shape)*factors)>max_voxels:
        raise ValueError("Resampling exceeds voxel memory budget; crop ROI first")
    return zoom(volume,factors,order=0 if mask else 1)

