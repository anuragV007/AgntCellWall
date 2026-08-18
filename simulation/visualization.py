"""
simulation/visualization.py

Visualization utilities for Naviclar-AI.

Creates:
    • Live visualization
    • GIF animations
    • PNG snapshots

Author: Anurag Vashisht
"""

from __future__ import annotations

import os

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np


class SimulationVisualizer:

    def __init__(self, config):

        self.config = config

        self.frames = []

        os.makedirs(
            config.output_directory,
            exist_ok=True
        )

    # -----------------------------------------------------

    def capture(self, wall):
        """
        Capture one simulation frame.
        """

        fig = plt.figure(
            figsize=self.config.figure_size
        )

        ax = fig.add_subplot(
            111,
            projection="3d"
        )

        # ----------------------------------------------
        # Collect bead coordinates
        # ----------------------------------------------

        x = []
        y = []
        z = []

        for bead in wall.iterate_beads():

            x.append(bead.position[0])
            y.append(bead.position[1])
            z.append(bead.position[2])

        # ----------------------------------------------
        # Plot beads
        # ----------------------------------------------

        ax.scatter(
            x,
            y,
            z,
            s=12,
            alpha=0.8
        )

        # ----------------------------------------------
        # Draw glycan strands
        # ----------------------------------------------

        for strand in wall.strands:

            xs = [b.position[0] for b in strand.beads]
            ys = [b.position[1] for b in strand.beads]
            zs = [b.position[2] for b in strand.beads]

            ax.plot(
                xs,
                ys,
                zs,
                linewidth=1
            )

        # ----------------------------------------------
        # Draw remodelers
        # ----------------------------------------------

        for enzyme in wall.remodelers:

            bead = wall.strands[
                enzyme.strand_index
            ].beads[
                enzyme.bead_index
            ]

            ax.scatter(
                bead.position[0],
                bead.position[1],
                bead.position[2],
                s=80,
                marker="*"
            )

        # ----------------------------------------------
        # Cosmetics
        # ----------------------------------------------

        ax.set_title("Naviclar-AI")

        ax.set_xlabel("X")

        ax.set_ylabel("Y")

        ax.set_zlabel("Z")

        ax.set_box_aspect([1, 1, 2])

        plt.tight_layout()

        # ----------------------------------------------
        # Convert figure to image
        # ----------------------------------------------

        fig.canvas.draw()

        image = np.asarray(
            fig.canvas.buffer_rgba()
        )[:, :, :3]

        self.frames.append(image)

        plt.close(fig)

    # -----------------------------------------------------

    def save_gif(
        self,
        filename=None,
        fps=15
    ):
        """
        Save animation as GIF.
        """

        if filename is None:

            filename = self.config.gif_filename

        path = os.path.join(
            self.config.output_directory,
            filename
        )

        imageio.mimsave(
            path,
            self.frames,
            fps=fps
        )

        print()

        print(f"GIF saved to: {path}")

    # -----------------------------------------------------

    def save_mp4(
        self,
        filename=None,
        fps=20
    ):
        """
        Save animation as MP4.
        """

        if filename is None:

            filename = self.config.mp4_filename

        path = os.path.join(
            self.config.output_directory,
            filename
        )

        writer = imageio.get_writer(
            path,
            fps=fps
        )

        for frame in self.frames:

            writer.append_data(frame)

        writer.close()

        print()

        print(f"MP4 saved to: {path}")

    # -----------------------------------------------------

    def save_snapshot(
        self,
        wall,
        filename="snapshot.png"
    ):
        """
        Save one static image.
        """

        fig = plt.figure(
            figsize=self.config.figure_size
        )

        ax = fig.add_subplot(
            111,
            projection="3d"
        )

        x = []
        y = []
        z = []

        for bead in wall.iterate_beads():

            x.append(bead.position[0])
            y.append(bead.position[1])
            z.append(bead.position[2])

        ax.scatter(
            x,
            y,
            z,
            s=15
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.config.output_directory,
                filename
            ),
            dpi=self.config.dpi
        )

        plt.close(fig)