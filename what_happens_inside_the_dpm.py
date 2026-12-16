#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *

dpm = make_dpm(grating_period=100e-6)
wf_in = referencewavefront(dpm)

after_grating = dpm.grating(wf_in)
before_holes = dpm.lens1(after_grating)
after_holes = dpm.holes(before_holes)
field = after_holes.electric_field
for i in range(len(field)):
    if np.abs(field[i]) == 0.:
        field[i] = 0+0j
wf_out = dpm.lens2(after_holes)

wf_out_back = wf_out #dpm.grating.backward(wf_out)
after_holes_back = dpm.lens2.backward(wf_out)
before_holes_back = dpm.holes.backward(after_holes_back)
field = before_holes_back.electric_field
for i in range(len(field)):
    if np.abs(field[i]) == 0.:
        field[i] = 0+0j
after_grating_back = dpm.lens1.backward(before_holes_back)
field = after_grating_back.electric_field
for i in range(len(field)):
    if np.abs(field[i]) == 0.:
        field[i] = 0+0j
wf_in_back = dpm.grating.backward(after_grating_back)

#%%
imshow_before_after(wf_in, wf_in_back)
imshow_before_after(after_grating, after_grating_back)
imshow_before_after(before_holes, before_holes_back)
imshow_before_after(after_holes, after_holes_back)
imshow_before_after(wf_out, wf_out_back)

#%%
imshow_amplitude_and_phase(wf_in, str(np.mean(wf_in.phase)))
# wf_in_back = make_mean_phase_0(wf_in_back, dpm)
imshow_amplitude_and_phase(wf_in_back, str(np.mean(wf_in_back.phase)))
hc.imshow_field(wf_in.electric_field)
plt.show()
hc.imshow_field(wf_in_back.electric_field)
plt.show()
#%%
imshow_amplitude_and_phase(after_grating, str(np.mean(after_grating.phase)))
# after_grating_back = make_mean_phase_0(after_grating_back, dpm)
imshow_amplitude_and_phase(after_grating_back, str(np.mean(after_grating_back.phase)))
# hc.imshow_field(after_grating.electric_field)
# plt.show()
# hc.imshow_field(after_grating_back.electric_field)
# plt.show()
#%%
_fig, axes = plt.subplots(ncols=5, nrows=2, layout='compressed',figsize=(4*5,4*2))

ax = axes[0,0]
hc.imshow_field(wf_in.electric_field, ax=ax)
ax.set_title("wf_in")
ax = axes[0,1]
hc.imshow_field(after_grating.electric_field, ax=ax)
ax.set_title("after_grating")
ax = axes[0,2]
hc.imshow_field(before_holes.electric_field, ax=ax)
ax.set_title("before_holes")
ax = axes[0,3]
hc.imshow_field(after_holes.electric_field, ax=ax)
ax.set_title("after_holes")
ax = axes[0,4]
hc.imshow_field(wf_out.electric_field, ax=ax)
ax.set_title("wf_out")

ax = axes[1,0]
hc.imshow_field(wf_in_back.electric_field, ax=ax)
ax.set_title("wf_in_back")
ax = axes[1,1]
hc.imshow_field(after_grating_back.electric_field, ax=ax)
ax.set_title("after_grating_back")
ax = axes[1,2]
hc.imshow_field(before_holes_back.electric_field, ax=ax)
ax.set_title("before_holes_back")
ax = axes[1,3]
hc.imshow_field(after_holes_back.electric_field, ax=ax)
ax.set_title("after_holes_back")
ax = axes[1,4]
hc.imshow_field(wf_out_back.electric_field, ax=ax)
ax.set_title("wf_out_back")

plt.show()
#%%
field = (before_holes.electric_field.shaped)
field = (after_holes_back.electric_field.shaped)
center = int(len(field)//2)
diam = 20
offset1 = 166
offset2 = 0
offset3 = -166
field1 = np.asarray(field[offset1+center-diam+1:offset1+center+diam, center-diam+1:center+diam])
field1 = hc.Field(field1.flatten(), hc.make_uniform_grid(field1.shape, 1))
field2 = np.asarray(field[offset2+center-diam+1:offset2+center+diam, center-diam+1:center+diam])
field2 = hc.Field(field2.flatten(), hc.make_uniform_grid(field2.shape, 1))
field3 = np.asarray(field[offset3+center-diam+1:offset3+center+diam, center-diam+1:center+diam])
field3 = hc.Field(field3.flatten(), hc.make_uniform_grid(field3.shape, 1))

plt.figure()
plt.subplot(1,3,1)
hc.imshow_field(field1)
plt.title("up")
plt.subplot(1,3,2)
hc.imshow_field(field2)
plt.title("middle")
plt.subplot(1,3,3)
hc.imshow_field(field3)
plt.title("down")
plt.suptitle("The three spots just before the holes")
plt.show()


# %%
