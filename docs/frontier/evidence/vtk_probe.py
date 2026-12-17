import time, sys, numpy as np, vtk
from vtk.util import numpy_support as ns
print("VTK", vtk.vtkVersion.GetVTKVersion())
def read_cube(p):
    L=open(p).read().split('\n'); n=int(L[2].split()[0]); o=np.array(L[2].split()[1:4],float)
    ax=[L[3+i].split() for i in range(3)]; shp=[int(a[0]) for a in ax]; sp=[float(ax[i][1+i]) for i in range(3)]
    data=np.array(' '.join(L[6+abs(n):]).split(),float).reshape(shp); return o,sp,data
o,sp,rho=read_cube(sys.argv[1]); _,_,elf=read_cube(sys.argv[2])
img=vtk.vtkImageData(); img.SetDimensions(*rho.shape); img.SetOrigin(*o); img.SetSpacing(*sp)
a=ns.numpy_to_vtk(rho.ravel(order='F'),deep=True); a.SetName('rho'); img.GetPointData().SetScalars(a)
b=ns.numpy_to_vtk(elf.ravel(order='F'),deep=True); b.SetName('ELF'); img.GetPointData().AddArray(b)
t=time.time()
mc=vtk.vtkFlyingEdges3D(); mc.SetInputData(img); mc.SetValue(0,0.05); mc.Update()
probe=vtk.vtkProbeFilter(); probe.SetInputConnection(mc.GetOutputPort()); probe.SetSourceData(img); probe.Update()
surf=probe.GetOutput(); surf.GetPointData().SetActiveScalars('ELF')
print("isosurface tris", surf.GetNumberOfCells(), f"{time.time()-t:.3f}s")
ren=vtk.vtkRenderer(); ren.SetBackground(1,1,1)
m=vtk.vtkPolyDataMapper(); m.SetInputData(surf); m.SetScalarRange(0,1); act=vtk.vtkActor(); act.SetMapper(m); act.GetProperty().SetOpacity(0.85); ren.AddActor(act)
# volume rendering of rho
vm=vtk.vtkSmartVolumeMapper(); vm.SetInputData(img)
ctf=vtk.vtkColorTransferFunction(); ctf.AddRGBPoint(0,0,0,1); ctf.AddRGBPoint(1,1,0,0)
otf=vtk.vtkPiecewiseFunction(); otf.AddPoint(0,0); otf.AddPoint(0.3,0.2); otf.AddPoint(5,0.6)
vp=vtk.vtkVolumeProperty(); vp.SetColor(ctf); vp.SetScalarOpacity(otf); vol=vtk.vtkVolume(); vol.SetMapper(vm); vol.SetProperty(vp)
ren2=vtk.vtkRenderer(); ren2.SetViewport(0.5,0,1,1); ren.SetViewport(0,0,0.5,1); ren2.AddVolume(vol); ren2.SetBackground(1,1,1)
bar=vtk.vtkScalarBarActor(); bar.SetLookupTable(m.GetLookupTable()); bar.SetTitle("ELF"); ren.AddViewProp(bar)
rw=vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.AddRenderer(ren); rw.AddRenderer(ren2); rw.SetSize(1200,600)
t=time.time(); rw.Render(); print(f"render {time.time()-t:.2f}s", rw.GetClassName())
w=vtk.vtkWindowToImageFilter(); w.SetInput(rw); wr=vtk.vtkPNGWriter(); wr.SetFileName('vtk_probe.png'); wr.SetInputConnection(w.GetOutputPort()); wr.Write()
# glTF export
ex=vtk.vtkGLTFExporter(); ex.SetRenderWindow(rw); ex.SetFileName('vtk_probe.gltf'); ex.InlineDataOn(); ex.Write()
import os; print("png", os.path.getsize('vtk_probe.png'), "gltf", os.path.getsize('vtk_probe.gltf'))
